"""Text-only features and product-disjoint evaluation cohorts."""

import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

LABELS = ("recommended", "not_recommended", "no_idea")
FIELDS = ("title", "body", "advantages", "disadvantages")
TARGET = "recommendation_status"
TRANSLATION = str.maketrans("يكأإى", "یکاای", "ـ\u200e\u200f")
MARKS = re.compile(r"[\u064b-\u065f\u0670]")


def normalize(value: str) -> str:
    """Keep negation and emoji. Treat half spaces as token boundaries."""
    text = unicodedata.normalize("NFKC", value).translate(TRANSLATION)
    return " ".join(MARKS.sub("", text).replace("\u200c", " ").split())


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    missing = {TARGET, "product_id"} - set(frame)
    fields = [name for name in FIELDS if name in frame]
    if missing or not fields:
        raise ValueError(f"Missing columns: {sorted(missing)}. Include text from {FIELDS}.")
    rows = frame.loc[frame[TARGET].isin(LABELS)].copy()
    rows["product_id"] = rows.product_id.fillna("").astype(str).str.strip()
    rows["text"] = rows[fields].fillna("").astype(str).agg(" ".join, axis=1).map(normalize)
    rows = rows.loc[rows.product_id.ne("") & rows.text.ne("")]
    return rows[["product_id", "text", TARGET]].reset_index(drop=True)


def load(path: Path, limit: int, seed: int) -> pd.DataFrame:
    """Project columns and retain a bounded uniform sample by random priority."""
    import numpy as np

    columns = {*FIELDS, "product_id", TARGET}
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        source = pq.ParquetFile(path)
        batches = source.iter_batches(batch_size=50000, columns=sorted(columns & set(source.schema.names)))
        frames = (batch.to_pandas() for batch in batches)
    else:
        frames = pd.read_csv(path, usecols=lambda c: c in columns, dtype=str, chunksize=50000)
    if limit < 1:
        raise ValueError("Sample limit must be positive")
    rng = np.random.default_rng(seed)
    sample = pd.DataFrame()
    for frame in frames:
        batch = prepare(frame)
        batch["_priority"] = rng.random(len(batch))
        sample = pd.concat([sample, batch], ignore_index=True).nsmallest(limit, "_priority")
    if sample.empty:
        raise ValueError("No usable labeled reviews")
    return sample.drop(columns="_priority").reset_index(drop=True)


def split(rows: pd.DataFrame, seed: int):
    """Assign products first, then exclude repeated text from later cohorts."""
    def partition(frame, fraction):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        left, right = next(splitter.split(frame, groups=frame.product_id))
        return frame.iloc[left], frame.iloc[right]

    train, rest = partition(rows, 0.2)
    valid, test = partition(rest, 0.5)
    seen = set()
    cohorts = {}
    for name, frame in zip(("train", "validation", "test"), (train, valid, test)):
        clean = frame.loc[~frame.text.isin(seen)].drop_duplicates(["product_id", "text", TARGET])
        seen.update(clean.text)
        if set(clean[TARGET]) != set(LABELS):
            raise ValueError(f"{name} lacks class coverage after filtering. Supply more diverse products.")
        cohorts[name] = clean.reset_index(drop=True)
    return cohorts
