"""
Standalone script to resume Config C (lr=3e-5) from epoch 2 checkpoint.
Completes epoch 3 and saves the final result.
"""
import json
import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

def main():
    from part3.data_prep import load_and_prepare, split_data, get_class_weights
    from part3.train import train_bert

    OUT_DIR = Path("part3")
    CHECKPOINT = "part3/checkpoints/epoch_2"

    log.info("Loading and preparing data (40K sample)...")
    t0 = time.time()
    df = load_and_prepare(sample_size=40_000, seed=42)
    splits = split_data(df, seed=42)
    class_weights = get_class_weights(splits["train"])
    log.info("Data prep done in %.1fs", time.time() - t0)

    log.info("=" * 70)
    log.info("CONFIG C (lr=3e-5, epochs=3) — RESUMING from epoch 2 checkpoint")
    log.info("Checkpoint: %s", CHECKPOINT)
    log.info("=" * 70)

    t0 = time.time()
    result = train_bert(
        splits["train"], splits["val"], class_weights, OUT_DIR,
        learning_rate=3e-5,
        num_epochs=3,
        resume_from=CHECKPOINT,
    )
    elapsed = time.time() - t0
    log.info("Config C done in %.1fs (%.1f min)", elapsed, elapsed / 60)

    # Evaluate on validation set
    from part3.evaluate import evaluate_bert
    metrics = evaluate_bert(splits["val"], OUT_DIR)
    result["config"] = {"name": "C_aggressive", "learning_rate": 3e-5, "num_epochs": 3}
    result["evaluation"] = metrics
    result["elapsed_seconds"] = elapsed

    macro_f1 = metrics["macro_f1"]
    log.info("Config C Final Macro F1: %.4f", macro_f1)

    # Save result
    result_path = OUT_DIR / "config_c_result.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    log.info("Result saved: %s", result_path)

    # Summary
    log.info("=" * 70)
    log.info("CONFIG C COMPLETE — Macro F1: %.4f", macro_f1)
    log.info("=" * 70)
    log.info("Comparison with previous configs:")
    log.info("  Config A (lr=1e-5, epochs=4): Macro F1 = 0.6298")
    log.info("  Config B (lr=2e-5, epochs=3): Macro F1 = 0.6450")
    log.info("  Config C (lr=3e-5, epochs=3): Macro F1 = %.4f", macro_f1)

if __name__ == "__main__":
    main()
