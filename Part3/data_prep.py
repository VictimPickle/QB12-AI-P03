"""
Data preparation for Part 3: Predicting Recommendation Status.

Pipeline:
1. Load comments.parquet (only needed columns to save RAM)
2. Concatenate text fields into a single 'text' column
3. Encode recommendation_status as integer labels
4. Stratified random sample to ~200K rows (preserves class ratios, prevents OOM during tokenization)
5. GroupShuffleSplit by product_id (80/10/10) to prevent product-level data leakage

WHY GroupShuffleSplit?
Reviews from the same product share vocabulary, sentiment, and even copy-paste text.
If product X's reviews appear in both train and test, the model memorizes product X
instead of learning generalizable sentiment patterns. GroupShuffleSplit guarantees
all reviews from a single product stay in the same split.

WHY Stratified Sample to 200K?
6.1M rows would OOM during HuggingFace Dataset tokenization. 200K rows is
mathematically sufficient for BERT convergence (BERT fine-tuning typically
needs 10K-100K examples for text classification). The stratified sampling
preserves the exact 67.6/24.2/8.2 class ratio.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

LABEL_MAP = {"recommended": 0, "not_recommended": 1, "no_idea": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
VALID_LABELS = set(LABEL_MAP.keys())
TEXT_COLS = ["title", "body", "advantages", "disadvantages"]


def load_and_prepare(
    parquet_path: str | Path = "data/processed/comments.parquet",
    sample_size: int = 40_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Load comments, build text, filter labels, stratified sample."""
    parquet_path = Path(parquet_path)

    # Load only needed columns to minimize RAM usage
    needed = ["id", "product_id"] + TEXT_COLS + ["recommendation_status"]
    log.info("Loading %s with columns: %s", parquet_path, needed)
    df = pd.read_parquet(parquet_path, columns=needed)
    log.info("Loaded %d rows", len(df))

    # Filter to valid labels only
    df = df[df["recommendation_status"].isin(VALID_LABELS)].copy()
    log.info("After label filter: %d rows", len(df))

    # Build text column: concatenate all text fields
    for col in TEXT_COLS:
        if col not in df.columns:
            df[col] = ""
    df["text"] = (
        df["title"].fillna("").astype(str)
        + " " + df["body"].fillna("").astype(str)
        + " " + df["advantages"].fillna("").astype(str)
        + " " + df["disadvantages"].fillna("").astype(str)
    )
    df["text"] = df["text"].str.strip()

    # Drop rows with empty text
    df = df[df["text"].str.len() > 0].copy()
    log.info("After text filter: %d rows", len(df))

    # Encode labels
    df["label"] = df["recommendation_status"].map(LABEL_MAP)

    # Stratified random sample to prevent OOM during tokenization
    if len(df) > sample_size:
        log.info("Stratified sampling %d -> %d rows (preserving class ratios)", len(df), sample_size)
        from sklearn.model_selection import train_test_split
        df, _ = train_test_split(
            df, train_size=sample_size, stratify=df["recommendation_status"], random_state=seed
        )
        df = df.reset_index(drop=True)
        log.info("Sampled to %d rows", len(df))

    log.info("Class distribution:\n%s", df["recommendation_status"].value_counts().to_string())
    return df.reset_index(drop=True)


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.1,
    val_size: float = 0.1,
    seed: int = 42,
) -> dict:
    """
    GroupShuffleSplit by product_id to prevent product-level data leakage.

    Split strategy:
    - First split: 80% train, 20% temp (group-aware)
    - Second split on temp: 50% val, 50% test -> final 80/10/10

    This guarantees no product's reviews appear in multiple splits.
    """
    groups = df["product_id"].values

    # Split 1: train (80%) vs temp (20%)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size + val_size, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    # Split 2: val (50% of temp) vs test (50% of temp)
    temp_groups = temp_df["product_id"].values
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_groups))

    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    # Log split sizes and class distributions
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        log.info("%s: %d rows | class dist: %s", name, len(split_df),
                 split_df["recommendation_status"].value_counts().to_dict())

    return {"train": train_df, "val": val_df, "test": test_df}


def get_class_weights(train_df: pd.DataFrame) -> np.ndarray:
    """Compute balanced class weights from training set frequencies.

    weight_i = total_samples / (num_classes * count_i)

    These weights are passed to CrossEntropyLoss so the model penalizes
    misclassification of minority classes (not_recommended=8.2%, no_idea=24.2%)
    more heavily than the majority class (recommended=67.6%).
    """
    counts = train_df["label"].value_counts().sort_index()
    total = counts.sum()
    n_classes = len(counts)
    weights = total / (n_classes * counts.values)
    log.info("Class weights: %s", dict(zip(LABEL_MAP.keys(), [f"{w:.3f}" for w in weights])))
    return weights.astype(np.float32)
