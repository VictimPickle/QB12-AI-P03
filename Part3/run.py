"""
Entry point for Part 3: Recommendation Status Prediction.

Usage:
    python -m part3.run --baseline          # LightGBM baseline (~3-5 min)
    python -m part3.run --bert              # BERT tuning loop (3 configs, ~1-2 hrs total)
    python -m part3.run --bert --resume-from-checkpoint part3/checkpoints/epoch_X_macro_f1_Y.pt
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from part3.data_prep import load_and_prepare, split_data, get_class_weights
from part3.train import train_baseline, train_bert
from part3.evaluate import evaluate_baseline, evaluate_bert

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

OUT_DIR = Path("part3")

# Hyperparameter tuning grid (mentor-mandated)
TUNE_GRID = [
    {"name": "A_conservative", "learning_rate": 1e-5, "num_epochs": 4},
    {"name": "B_standard",     "learning_rate": 2e-5, "num_epochs": 3},
    {"name": "C_aggressive",   "learning_rate": 3e-5, "num_epochs": 3},
]


def main():
    parser = argparse.ArgumentParser(description="Part 3: Recommendation Status Prediction")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--baseline", action="store_true", help="Train TF-IDF + LightGBM baseline")
    group.add_argument("--bert", action="store_true", help="Fine-tune Persian BERT (tuning loop)")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                        help="Path to checkpoint file to resume BERT training from")
    parser.add_argument("--sample-size", type=int, default=40_000, help="Number of rows to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # --- Data Preparation (once, shared across all configs) ---
    log.info("Preparing data (sample_size=%d)...", args.sample_size)
    t0 = time.time()
    df = load_and_prepare(sample_size=args.sample_size, seed=args.seed)
    splits = split_data(df, seed=args.seed)
    class_weights = get_class_weights(splits["train"])
    log.info("Data prep done in %.1fs", time.time() - t0)

    if args.baseline:
        # --- Baseline ---
        log.info("Starting baseline training...")
        t0 = time.time()
        results = train_baseline(splits["train"], splits["val"], OUT_DIR)
        log.info("Baseline training done in %.1fs", time.time() - t0)

        metrics = evaluate_baseline(splits["val"], OUT_DIR)
        results["evaluation"] = metrics

        results_path = OUT_DIR / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        log.info("Results saved: %s", results_path)

    elif args.bert:
        # --- BERT Hyperparameter Tuning Loop ---
        all_results = []
        best_macro_f1 = -1.0
        best_config_name = None

        for i, config in enumerate(TUNE_GRID):
            config_name = config["name"]
            lr = config["learning_rate"]
            epochs = config["num_epochs"]

            log.info("=" * 70)
            log.info("CONFIG %d/%d: %s (lr=%.1e, epochs=%d)",
                     i + 1, len(TUNE_GRID), config_name, lr, epochs)
            log.info("=" * 70)

            # Clean up previous config's artifacts to save disk (skip if resuming from checkpoint)
            if not (i == 0 and args.resume_from_checkpoint):
                _clean_bert_artifacts(OUT_DIR)

            t0 = time.time()
            result = train_bert(
                splits["train"], splits["val"], class_weights, OUT_DIR,
                learning_rate=lr,
                num_epochs=epochs,
                resume_from=args.resume_from_checkpoint if i == 0 else None,
            )
            elapsed = time.time() - t0
            log.info("Config %s done in %.1fs (%.1f min)", config_name, elapsed, elapsed / 60)

            # Evaluate on validation set
            metrics = evaluate_bert(splits["val"], OUT_DIR)
            result["config"] = config
            result["evaluation"] = metrics
            result["elapsed_seconds"] = elapsed
            all_results.append(result)

            macro_f1 = metrics["macro_f1"]
            log.info("Config %s Macro F1: %.4f", config_name, macro_f1)

            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_config_name = config_name
                # Save best model permanently
                _promote_best_model(OUT_DIR)
                log.info("New best: Config %s (Macro F1: %.4f)", config_name, best_macro_f1)

        # --- Final Summary ---
        log.info("=" * 70)
        log.info("TUNING COMPLETE — BEST CONFIG: %s (Macro F1: %.4f)", best_config_name, best_macro_f1)
        log.info("=" * 70)
        for r in all_results:
            cfg = r["config"]
            f1 = r["evaluation"]["macro_f1"]
            log.info("  %s: lr=%.1e, epochs=%d -> Macro F1=%.4f (%.1f min)",
                     cfg["name"], cfg["learning_rate"], cfg["num_epochs"], f1, r["elapsed_seconds"] / 60)

        # Save all results
        summary = {
            "best_config": best_config_name,
            "best_macro_f1": best_macro_f1,
            "all_configs": all_results,
        }
        results_path = OUT_DIR / "results.json"
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        log.info("Results saved: %s", results_path)


def _clean_bert_artifacts(out_dir: Path):
    """Remove BERT artifacts from previous config to save disk space."""
    import shutil
    for p in [
        out_dir / "checkpoints",
        out_dir / "bert_best_model",
        out_dir / "bert_metrics.json",
        out_dir / "bert_confusion_matrix.png",
    ]:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file():
            p.unlink(missing_ok=True)


def _promote_best_model(out_dir: Path):
    """Copy the current bert_best_model to a stable location."""
    import shutil
    src = out_dir / "bert_best_model"
    dst = out_dir / "bert_best_model_final"
    if src.exists():
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)


if __name__ == "__main__":
    main()
