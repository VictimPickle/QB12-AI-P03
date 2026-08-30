"""
Final training script for Part 3: Recommendation Status Prediction.

Specs:
- Best LR from tuning: 2e-5
- 20% trainable params (freeze embeddings + layers 0-7, train layers 8-11 + classifier)
- 200K stratified sample with GroupShuffleSplit
- Class-weighted CrossEntropyLoss
- fp16 mixed precision
- Gradient accumulation (batch=8, accum=4)
- Early stopping patience=2 on val Macro F1
- Save checkpoints each epoch + best model
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

LABEL_NAMES = ["recommended", "not_recommended", "no_idea"]
CHECKPOINT_DIR = Path("part3/checkpoints_final")
BEST_MODEL_DIR = Path("part3/bert_best_model_final")
OUT_DIR = Path("part3")


def load_and_prepare_final(sample_size: int = 200_000, seed: int = 42):
    """Load full data and stratified sample to 200K."""
    from part3.data_prep import load_and_prepare, split_data, get_class_weights
    log.info("Loading data for final training (sample_size=%d)...", sample_size)
    df = load_and_prepare(sample_size=sample_size, seed=seed)
    splits = split_data(df, seed=seed)
    class_weights = get_class_weights(splits["train"])
    return splits, class_weights


def freeze_20_percent(model):
    """Freeze embeddings + layers 0-7, keep layers 8-11 + classifier trainable.

    BERT-base has 12 transformer layers (0-11) + embeddings + classifier.
    Total params ~110M. Freezing embeddings + layers 0-7 leaves ~20% trainable.
    """
    total_params = sum(p.numel() for p in model.parameters())
    log.info("Total parameters: %d (%.1fM)", total_params, total_params / 1e6)

    # Freeze ALL embeddings
    for param in model.bert.embeddings.parameters():
        param.requires_grad = False
    log.info("Frozen embeddings: %d params", sum(p.numel() for p in model.bert.embeddings.parameters()))

    # Freeze layers 0-7, keep 8-11
    for i, layer in enumerate(model.bert.encoder.layer):
        if i < 8:
            for param in layer.parameters():
                param.requires_grad = False
        else:
            for param in layer.parameters():
                param.requires_grad = True
            log.info("Layer %d trainable: %d params", i, sum(p.numel() for p in layer.parameters()))

    # Classifier is always trainable
    for param in model.classifier.parameters():
        param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100.0 * trainable_params / total_params
    log.info("Trainable parameters: %d (%.1f%% of total)", trainable_params, pct)
    return pct


def train_final(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    class_weights: np.ndarray,
    model_name: str = "HooshvareLab/bert-fa-base-uncased",
    max_length: int = 128,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 4,
    num_epochs: int = 3,
    learning_rate: float = 2e-5,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    patience: int = 2,
):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformers import get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Tokenize
    log.info("Tokenizing training set (%d rows)...", len(train_df))
    t0 = time.time()
    train_encodings = tokenizer(
        train_df["text"].tolist(), truncation=True, padding=True,
        max_length=max_length, return_tensors=None,
    )
    log.info("Tokenizing validation set (%d rows)...", len(val_df))
    val_encodings = tokenizer(
        val_df["text"].tolist(), truncation=True, padding=True,
        max_length=max_length, return_tensors=None,
    )
    log.info("Tokenization done in %.1fs", time.time() - t0)

    # Datasets
    class ReviewDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_dataset = ReviewDataset(train_encodings, train_df["label"].values)
    val_dataset = ReviewDataset(val_encodings, val_df["label"].values)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)

    # Model
    log.info("Loading model: %s", model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, problem_type="single_label_classification",
    )
    model.to(device)

    # Freeze 80% of parameters
    trainable_pct = freeze_20_percent(model)

    # Class-weighted loss
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights_tensor)
    log.info("Class weights: %s", [f"{w:.3f}" for w in class_weights])

    # Optimizer — only for trainable params
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
         "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=learning_rate)

    # Scheduler
    total_steps = (len(train_loader) // gradient_accumulation_steps) * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    # Early stopping
    best_macro_f1 = 0.0
    patience_counter = 0

    # Ensure dirs exist
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    use_amp = device.type == "cuda"

    for epoch in range(num_epochs):
        log.info("=" * 60)
        log.info("Epoch %d/%d", epoch + 1, num_epochs)
        log.info("=" * 60)

        # --- Train ---
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            if use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = model(**{k: v for k, v in batch.items() if k != "labels"})
                    loss = loss_fn(outputs.logits, batch["labels"])
                    loss = loss / gradient_accumulation_steps
                loss.backward()
            else:
                outputs = model(**{k: v for k, v in batch.items() if k != "labels"})
                loss = loss_fn(outputs.logits, batch["labels"])
                loss = loss / gradient_accumulation_steps
                loss.backward()

            total_loss += loss.item() * gradient_accumulation_steps

            if (step + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if (step + 1) % 100 == 0:
                log.info("  Step %d/%d | Loss: %.4f", step + 1, len(train_loader), loss.item() * gradient_accumulation_steps)

        avg_loss = total_loss / len(train_loader)
        train_time = time.time() - t0
        log.info("Train loss: %.4f | Time: %.1fs (%.1f min)", avg_loss, train_time, train_time / 60)

        # --- Validate ---
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        outputs = model(**{k: v for k, v in batch.items() if k != "labels"})
                else:
                    outputs = model(**{k: v for k, v in batch.items() if k != "labels"})
                preds = torch.argmax(outputs.logits, dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch["labels"].cpu().numpy())

        val_macro_f1 = f1_score(all_labels, all_preds, average="macro")
        log.info("Val Macro F1: %.4f", val_macro_f1)
        log.info("\n%s", classification_report(all_labels, all_preds, target_names=LABEL_NAMES))

        # --- Checkpoint ---
        ckpt_dir = CHECKPOINT_DIR / f"epoch_{epoch+1}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        meta = {
            "epoch": epoch,
            "best_macro_f1": best_macro_f1,
            "val_macro_f1": val_macro_f1,
            "model_name": model_name,
            "trainable_param_pct": trainable_pct,
        }
        with open(ckpt_dir / "checkpoint_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        log.info("Checkpoint saved: %s", ckpt_dir)

        # --- Early stopping ---
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            patience_counter = 0
            model.save_pretrained(BEST_MODEL_DIR)
            tokenizer.save_pretrained(BEST_MODEL_DIR)
            log.info("New best model saved (Macro F1: %.4f)", best_macro_f1)
        else:
            patience_counter += 1
            log.info("No improvement for %d epochs (patience=%d)", patience_counter, patience)
            if patience_counter >= patience:
                log.info("Early stopping triggered at epoch %d", epoch + 1)
                break

    return {
        "best_macro_f1": float(best_macro_f1),
        "epochs_trained": epoch + 1,
        "trainable_param_pct": trainable_pct,
    }


def evaluate_on_test(test_df: pd.DataFrame, model_dir: Path = BEST_MODEL_DIR):
    """Evaluate best model on test set."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)

    encodings = tokenizer(
        test_df["text"].tolist(), truncation=True, padding=True, max_length=128, return_tensors=None
    )

    class EvalDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            return {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}

    dataset = EvalDataset(encodings, test_df["label"].values)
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

    y_true = test_df["label"].values
    y_pred = np.array(all_preds)

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    accuracy = (y_true == y_pred).mean()
    report = classification_report(y_true, y_pred, target_names=LABEL_NAMES, output_dict=True)
    report_str = classification_report(y_true, y_pred, target_names=LABEL_NAMES)

    log.info("=== FINAL TEST SET EVALUATION ===")
    log.info("Macro F1: %.4f", macro_f1)
    log.info("Accuracy: %.4f", accuracy)
    log.info("\n%s", report_str)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Final Model - Confusion Matrix (Test Set)")
    plt.tight_layout()
    cm_path = OUT_DIR / "final_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    log.info("Confusion matrix saved: %s", cm_path)

    return {
        "final_macro_f1": float(macro_f1),
        "accuracy": float(accuracy),
        "per_class_f1": {name: report[name]["f1-score"] for name in LABEL_NAMES},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def main():
    t_start = time.time()

    # Load data (200K stratified sample)
    splits, class_weights = load_and_prepare_final(sample_size=200_000, seed=42)

    # Train with 20% params, lr=2e-5
    log.info("=" * 70)
    log.info("FINAL TRAINING: 20%% params, lr=2e-5, 200K rows")
    log.info("=" * 70)

    t0 = time.time()
    train_result = train_final(
        splits["train"], splits["val"], class_weights,
        learning_rate=2e-5,
        num_epochs=3,
        patience=2,
    )
    train_time = time.time() - t0
    log.info("Final training done in %.1fs (%.1f min, %.1f hrs)", train_time, train_time / 60, train_time / 3600)

    # Evaluate on test set
    log.info("=" * 70)
    log.info("EVALUATING ON HELD-OUT TEST SET")
    log.info("=" * 70)
    eval_result = evaluate_on_test(splits["test"])

    # Save combined results
    results = {
        "best_config": {
            "name": "B_standard",
            "learning_rate": 2e-5,
            "num_epochs": 3,
            "macro_f1_tuning": 0.6450,
        },
        "best_macro_f1_tuning": 0.6450,
        "final_macro_f1_test": eval_result["final_macro_f1"],
        "accuracy": eval_result["accuracy"],
        "per_class_f1": eval_result["per_class_f1"],
        "confusion_matrix": eval_result["confusion_matrix"],
        "trainable_param_percentage": train_result["trainable_param_pct"],
        "epochs_trained": train_result["epochs_trained"],
        "sample_size": 200_000,
        "total_time_seconds": time.time() - t_start,
    }

    results_path = OUT_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log.info("Final results saved: %s", results_path)

    total_time = time.time() - t_start
    log.info("=" * 70)
    log.info("ALL DONE in %.1f hrs", total_time / 3600)
    log.info("  Tuning best Macro F1:  0.6450")
    log.info("  Final test Macro F1:   %.4f", eval_result["final_macro_f1"])
    log.info("  Final test Accuracy:   %.4f", eval_result["accuracy"])
    log.info("  Trainable params:      %.1f%%", train_result["trainable_param_pct"])
    log.info("=" * 70)


if __name__ == "__main__":
    main()
