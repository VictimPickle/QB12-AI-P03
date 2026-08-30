"""
Evaluation module for Part 3: Baseline (LightGBM) and Advanced (BERT).

Generates confusion matrix, per-class metrics, and saves results to JSON.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report, f1_score, ConfusionMatrixDisplay
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

LABEL_NAMES = ["recommended", "not_recommended", "no_idea"]


def evaluate_baseline(val_df: pd.DataFrame, out_dir: Path) -> dict:
    """Evaluate LightGBM baseline on validation set."""
    import joblib

    bundle = joblib.load(out_dir / "lightgbm_model.joblib")
    vec = bundle["vectorizer"]
    model = bundle["model"]

    X_val = vec.transform(val_df["text"])
    y_val = val_df["label"].values
    preds = model.predict(X_val)

    return _compute_metrics(y_val, preds, "baseline", out_dir)


def evaluate_bert(val_df: pd.DataFrame, out_dir: Path) -> dict:
    """Evaluate fine-tuned BERT on validation set."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_path = out_dir / "bert_best_model"

    tokenizer = AutoTokenizer.from_pretrained(best_path)
    model = AutoModelForSequenceClassification.from_pretrained(best_path).to(device)

    encodings = tokenizer(
        val_df["text"].tolist(), truncation=True, padding=True, max_length=128, return_tensors=None
    )

    class EvalDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            return {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}

    dataset = EvalDataset(encodings, val_df["label"].values)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    outputs = model(**batch)
            else:
                outputs = model(**batch)
            all_preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().numpy())

    return _compute_metrics(val_df["label"].values, np.array(all_preds), "bert", out_dir)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_dir: Path) -> dict:
    """Compute metrics and save confusion matrix."""
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, target_names=LABEL_NAMES, output_dict=True)
    report_str = classification_report(y_true, y_pred, target_names=LABEL_NAMES)

    log.info("=== %s Evaluation ===", model_name.upper())
    log.info("Macro F1: %.4f", macro_f1)
    log.info("\n%s", report_str)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"{model_name.upper()} - Confusion Matrix")
    plt.tight_layout()
    cm_path = out_dir / f"{model_name}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    log.info("Confusion matrix saved: %s", cm_path)

    # Save metrics JSON
    metrics = {
        "model": model_name,
        "macro_f1": float(macro_f1),
        "per_class": {name: report[name] for name in LABEL_NAMES},
        "confusion_matrix": cm.tolist(),
    }
    metrics_path = out_dir / f"{model_name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    log.info("Metrics saved: %s", metrics_path)

    return metrics
