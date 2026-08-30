"""
مجموعه‌ی ارزیابی مستقل برای بخش ۴ (تحلیل مدیریتی).

عمداً به eval/eval_harness.py یا eval/llm_judge.py وابسته نیست — بخش ۴ خودش مستقل
ارزیابی می‌شود. اکثر تست‌ها deterministic و بدون تماس API هستند (چون منطق بخش ۴
اصلاً LLM-محور نیست)؛ فقط تست grounding در صورت وجود فایل تفسیر LLM اجرا می‌شود.

اجرا:
    python -m eval.analytics_eval --run-all
    python -m eval.analytics_eval --smoke-test    (با داده‌ی synthetic، برای اجرای سریع/CI)
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.manager_analytics import (
    brand_recommendation_breakdown,
    low_recommendation_high_volume,
    negative_keyword_analysis,
    prepare_comments_with_product_meta,
    wilson_lower_bound,
    wilson_score_interval,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. کیفیت داده
# ---------------------------------------------------------------------------

def test_data_quality(products: pd.DataFrame, comments: pd.DataFrame) -> dict:
    checks = {}
    checks["products_has_duplicate_id"] = bool(products["id"].duplicated().any())
    checks["comments_has_duplicate_id"] = bool(comments["id"].duplicated().any())
    checks["comments_orphan_product_id_count"] = int((~comments["product_id"].isin(products["id"])).sum())
    checks["comments_missing_recommendation_status"] = int(comments["recommendation_status"].isna().sum())
    valid_labels = {"recommended", "not_recommended", "no_idea"}
    checks["comments_invalid_recommendation_status_count"] = int(
        (~comments["recommendation_status"].isin(valid_labels)).sum()
    )
    passed = (
        not checks["products_has_duplicate_id"]
        and not checks["comments_has_duplicate_id"]
        and checks["comments_orphan_product_id_count"] == 0
        and checks["comments_invalid_recommendation_status_count"] == 0
    )
    return {"passed": passed, "details": checks}


# ---------------------------------------------------------------------------
# 2. بازتولیدپذیری
# ---------------------------------------------------------------------------

def test_reproducibility(comments_meta: pd.DataFrame) -> dict:
    r1 = low_recommendation_high_volume(comments_meta, min_reviews=10, top_n=20)
    r2 = low_recommendation_high_volume(comments_meta, min_reviews=10, top_n=20)
    identical = r1.table.equals(r2.table) and r1.threshold_used == r2.threshold_used
    return {"passed": bool(identical), "details": {"tables_identical": bool(identical)}}


# ---------------------------------------------------------------------------
# 3. صحت تجمیع — روی داده‌ی دستی با جواب از پیش معلوم
# ---------------------------------------------------------------------------

def test_aggregation_correctness() -> dict:
    # ۳ محصول، اعداد دستی طراحی‌شده تا جواب wilson lower bound و pct_recommended دستی قابل‌محاسبه باشد
    comments = pd.DataFrame({
        "comment_id": range(1, 13),
        "product_id": [1] * 5 + [2] * 5 + [3] * 2,
        "recommendation_status": (
            ["recommended"] * 4 + ["not_recommended"] * 1
            + ["recommended"] * 2 + ["not_recommended"] * 3
            + ["recommended"] * 2
        ),
        "title_fa": ["p"] * 12, "Brand": ["b"] * 12, "Category1": ["c1"] * 12, "Category2": ["c2"] * 12,
    })

    result = low_recommendation_high_volume(comments, min_reviews=2, top_n=10)
    table = result.table.set_index("product_id")

    errors = []
    expected_pct = {1: 4 / 5, 2: 2 / 5, 3: 2 / 2}
    for pid, exp in expected_pct.items():
        got = table.loc[pid, "pct_recommended"]
        if not np.isclose(got, exp):
            errors.append(f"product {pid}: expected pct_recommended={exp}, got={got}")

    # محصول ۳ فقط ۲ نظر دارد و هر دو recommended -> pct=۱۰۰٪ ولی wilson lower bound باید به‌وضوح کمتر از ۱ باشد
    wlb_small_sample = table.loc[3, "wilson_lower_bound"]
    if not (0 < wlb_small_sample < 1):
        errors.append(f"product 3 (n=2, 100% rec) wilson_lower_bound should be in (0,1), got {wlb_small_sample}")

    # محصول با نرخ بالاتر خام (۳) نباید لزوماً از محصول با نمونه‌ی بزرگ‌تر (۱) در wilson_lower_bound بالاتر باشد
    if not (table.loc[1, "wilson_lower_bound"] > table.loc[3, "wilson_lower_bound"]):
        errors.append(
            "expected wilson_lower_bound of product 1 (n=5, 80%) to exceed product 3 (n=2, 100%) "
            "since Wilson correction should penalize the tiny sample"
        )

    return {"passed": len(errors) == 0, "details": {"errors": errors, "table": table.to_dict()}}


# ---------------------------------------------------------------------------
# 4. حساسیت به آستانه
# ---------------------------------------------------------------------------

def test_threshold_sensitivity(comments_meta: pd.DataFrame, thresholds: list[float] | None = None) -> dict:
    thresholds = thresholds or [5, 10, 20, 50]
    rankings = {}
    n_flagged = {}
    for t in thresholds:
        r = low_recommendation_high_volume(comments_meta, min_reviews=t, top_n=1000)
        rankings[t] = r.table.set_index("product_id")["wilson_lower_bound"].rank()
        n_flagged[t] = len(r.table)

    correlations = {}
    for i in range(len(thresholds) - 1):
        t1, t2 = thresholds[i], thresholds[i + 1]
        common = rankings[t1].index.intersection(rankings[t2].index)
        if len(common) >= 5:
            corr, _ = spearmanr(rankings[t1].loc[common], rankings[t2].loc[common])
            correlations[f"{t1}_vs_{t2}"] = None if np.isnan(corr) else float(corr)
        else:
            correlations[f"{t1}_vs_{t2}"] = None  # داده‌ی همپوشان کافی نبود

    return {
        "passed": True,  # این تست اطلاعاتی است، نه pass/fail قطعی — نتیجه باید در گزارش تفسیر شود
        "details": {"n_flagged_by_threshold": n_flagged, "rank_correlation_between_thresholds": correlations},
    }


# ---------------------------------------------------------------------------
# 5. پایداری رتبه‌بندی (bootstrap)
# ---------------------------------------------------------------------------

def test_ranking_stability(comments_meta: pd.DataFrame, n_bootstrap: int = 30, top_k: int = 20,
                             seed: int = 42) -> dict:
    base = low_recommendation_high_volume(comments_meta, min_reviews=10, top_n=top_k)
    if base.table.empty:
        return {"passed": False, "details": {"reason": "no data to bootstrap"}}

    base_rank = base.table.set_index("product_id")["wilson_lower_bound"].rank()
    rng = np.random.default_rng(seed)
    correlations = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(comments_meta), size=len(comments_meta))
        sample = comments_meta.iloc[idx]
        r = low_recommendation_high_volume(sample, min_reviews=10, top_n=top_k)
        if r.table.empty:
            continue
        boot_rank = r.table.set_index("product_id")["wilson_lower_bound"].rank()
        common = base_rank.index.intersection(boot_rank.index)
        if len(common) >= 5:
            corr, _ = spearmanr(base_rank.loc[common], boot_rank.loc[common])
            if not np.isnan(corr):
                correlations.append(corr)

    mean_corr = float(np.mean(correlations)) if correlations else None
    return {
        "passed": mean_corr is not None and mean_corr > 0.5,
        "details": {
            "n_bootstrap_runs_used": len(correlations),
            "mean_spearman_correlation_vs_original": mean_corr,
            "note": "همبستگی پایین یعنی رتبه‌بندی نسبت به نمونه‌گیری مجدد ناپایدار است "
                    "(معمولاً نشانه‌ی حجم نظر کم در بیشتر محصولات).",
        },
    }


# ---------------------------------------------------------------------------
# 6. کیفیت استخراج کلمات کلیدی منفی
# ---------------------------------------------------------------------------

def test_negative_keyword_quality() -> dict:
    planted_keywords = ["بسته‌بندی", "دوام", "کیفیت"]
    stopword_like = ["این", "است", "خیلی", "که", "برای"]

    texts = (
        ["بسته‌بندی محصول بد بود و کیفیت پایینی داشت"] * 15
        + ["دوام محصول کم است و کیفیت پایین است"] * 12
        + ["این محصول خیلی خوب است"] * 3  # عمداً پر از stopword، کم‌اطلاع
    )
    comments = pd.DataFrame({"disadvantages": texts})
    result = negative_keyword_analysis(comments, top_n=15)
    top_keywords = set(result.table["keyword"])

    errors = []
    for kw in planted_keywords:
        if kw not in top_keywords:
            errors.append(f"expected planted keyword '{kw}' in top results, not found")
    for sw in stopword_like:
        if sw in top_keywords:
            errors.append(f"stopword-like token '{sw}' leaked into top keywords")

    return {"passed": len(errors) == 0, "details": {"errors": errors, "top_keywords": sorted(top_keywords)}}


# ---------------------------------------------------------------------------
# 7. Grounding بررسی تفسیر LLM (اختیاری، بدون فراخوانی جدید API)
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def test_llm_grounding(interpretation_text: str, source_tables: dict[str, pd.DataFrame],
                         tolerance: float = 0.5) -> dict:
    """هر عددی که در متن تفسیر LLM آمده را با اعداد موجود در جدول‌های منبع مقایسه می‌کند.

    این یک بررسی deterministic است (بدون judge دیگر) — صرفاً می‌سنجد که آیا عدد ادعاشده
    در داده‌ی منبع (یا نسخه‌ی درصدی آن، با تلورانس) واقعاً وجود دارد یا نه.
    """
    claimed_numbers = {float(x) for x in _NUMBER_RE.findall(interpretation_text)}

    source_numbers: set[float] = set()
    for df in source_tables.values():
        for col in df.select_dtypes(include=[np.number]).columns:
            for v in df[col].dropna().tolist():
                source_numbers.add(round(float(v), 4))
                source_numbers.add(round(float(v) * 100, 4))  # نسخه‌ی درصدی (مثلاً نرخ ۰.۸ -> ۸۰٪)

    ungrounded = []
    for n in claimed_numbers:
        if any(abs(n - s) <= tolerance for s in source_numbers):
            continue
        if n <= 100 and any(abs(n - round(s * 100, 4)) <= tolerance for s in source_numbers if s <= 1):
            continue
        ungrounded.append(n)

    grounding_rate = 1 - (len(ungrounded) / len(claimed_numbers)) if claimed_numbers else 1.0
    return {
        "passed": grounding_rate >= 0.8,
        "details": {
            "n_numbers_claimed": len(claimed_numbers),
            "n_ungrounded": len(ungrounded),
            "ungrounded_numbers": sorted(ungrounded),
            "grounding_rate": round(grounding_rate, 3),
        },
    }


# ---------------------------------------------------------------------------
# اجرای کامل
# ---------------------------------------------------------------------------

def run_all(products: pd.DataFrame, comments: pd.DataFrame, out_dir: Path,
            interpretation_files: dict[str, Path] | None = None) -> dict:
    comments_meta = prepare_comments_with_product_meta(comments, products)

    results = {
        "data_quality": test_data_quality(products, comments),
        "reproducibility": test_reproducibility(comments_meta),
        "aggregation_correctness": test_aggregation_correctness(),
        "threshold_sensitivity": test_threshold_sensitivity(comments_meta),
        "ranking_stability": test_ranking_stability(comments_meta),
        "negative_keyword_quality": test_negative_keyword_quality(),
    }

    if interpretation_files:
        for name, path in interpretation_files.items():
            if not Path(path).exists():
                continue
            text = Path(path).read_text(encoding="utf-8")
            if name == "low_recommendation":
                r = low_recommendation_high_volume(comments_meta, min_reviews=10, top_n=20)
                tables = {"low_recommendation_high_volume": r.table}
            elif name == "brand_analysis":
                r = brand_recommendation_breakdown(comments_meta)
                tables = {"brand_recommendation_breakdown": r.table}
            elif name == "negative_keywords":
                r = negative_keyword_analysis(comments)
                tables = {"negative_keywords": r.table}
            else:
                continue
            results[f"llm_grounding_{name}"] = test_llm_grounding(text, tables)

    n_passed = sum(1 for v in results.values() if v["passed"])
    summary = {"n_tests": len(results), "n_passed": n_passed, "results": results}

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "analytics_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    log.info("Eval done: %d/%d tests passed. Report: %s", n_passed, len(results),
              out_dir / "analytics_eval_report.json")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--smoke-test", action="store_true",
                     help="به‌جای خواندن data/processed، از داده‌ی synthetic برای اجرای سریع استفاده کن")
    args = ap.parse_args()

    if args.smoke_test:
        from analysis.synthetic_data import generate_synthetic_dataset
        from src.data_prep import clean_comments, clean_products

        products_raw, comments_raw = generate_synthetic_dataset()
        products = clean_products(products_raw)
        comments = clean_comments(comments_raw)
        comments = comments[comments["product_id"].isin(products["id"])]
    else:
        products = pd.read_parquet(Path(args.data_dir) / "products.parquet")
        comments = pd.read_parquet(Path(args.data_dir) / "comments.parquet")

    summary = run_all(products, comments, Path(args.out_dir))
    print(json.dumps({k: v["passed"] for k, v in summary["results"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
