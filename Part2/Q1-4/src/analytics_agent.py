"""
بخش ۴: تحلیل سطح دسته برای مدیران فروشگاه — نقطه‌ی ورود CLI.

این فایل فقط ارکستراسیون است: داده را بار می‌کند، توابع خالص analysis/manager_analytics.py
را صدا می‌زند، خروجی را ذخیره می‌کند و (اختیاری) یک تفسیر متنی از LLM می‌گیرد.
هیچ محاسبه‌ی آماری‌ای مستقیماً اینجا انجام نمی‌شود — منبع حقیقت همیشه analysis/ است.

وابستگی عمداً حداقلی است: pandas + (اختیاری) src.llm_client. هیچ importی از
retrieval.py, indexing.py, search_agent.py, qa_agent.py, compare_agent.py,
recommendation_model.py یا cli.py وجود ندارد.

اجرا:
    python -m src.analytics_agent --run-all
    python -m src.analytics_agent --eda
    python -m src.analytics_agent --low-recommendation --category1 "کیف و کفش"
    python -m src.analytics_agent --brand-analysis --with-interpretation
    python -m src.analytics_agent --negative-keywords --top-n-keywords 40
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from analysis.eda import run_full_eda, run_schema_validation
from analysis.manager_analytics import (
    brand_recommendation_breakdown,
    low_recommendation_high_volume,
    negative_keyword_analysis,
    prepare_comments_with_product_meta,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

INTERPRET_SYSTEM = """تو تحلیل‌گر داده‌ی فروشگاه دیجی‌کالا هستی.
فقط بر اساس جدول‌های آماری زیر (خروجی pandas) که به‌عنوان JSON داده شده‌اند صحبت کن.
هرگز عدد جدیدی که در جدول نیست تولید یا حدس نزن.
پاسخ را دقیقاً در دو بخش جدا بنویس:
«مشاهدات»: صرفاً بازگویی اعداد جدول به فارسی روان (بدون تفسیر).
«تفسیر»: برداشت تحلیلی خودت از این اعداد برای مدیر — با ذکر صریح این‌که این یک استنتاج است نه واقعیت قطعی،
و در صورتی که حجم نمونه کم یا داده ناقص است، این محدودیت را صراحتاً ذکر کن."""


def _load_processed(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    products = pd.read_parquet(data_dir / "products.parquet")
    comments = pd.read_parquet(data_dir / "comments.parquet")
    return products, comments


def run_eda(products: pd.DataFrame, comments: pd.DataFrame, out_dir: Path) -> dict:
    schema = run_schema_validation(products, comments, out_dir=out_dir)
    summary = run_full_eda(products, comments, out_dir=out_dir)
    log.info("EDA done. Suggested thresholds: %s",
              {k: v["value"] for k, v in summary["suggested_thresholds"].items()})
    return {"schema_validation": schema, "eda": summary}


def run_low_recommendation(comments_meta: pd.DataFrame, out_dir: Path, category1: str | None,
                            category2: str | None, min_reviews: float | None,
                            high_volume_percentile: float, top_n: int, with_interpretation: bool):
    result = low_recommendation_high_volume(
        comments_meta, category1=category1, category2=category2,
        min_reviews=min_reviews, high_volume_percentile=high_volume_percentile, top_n=top_n,
    )
    out_path = out_dir / "low_recommendation_high_volume.csv"
    result.table.to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info("low_recommendation_high_volume: threshold=%.1f (%s), %d/%d products flagged -> %s",
              result.threshold_used, result.threshold_source, result.n_products_flagged,
              result.n_products_considered, out_path)

    interpretation = None
    if with_interpretation and not result.table.empty:
        interpretation = _interpret(
            "پرتکرارترین محصولات با حجم نظر بالا اما نرخ پیشنهاد پایین کدام‌اند؟",
            {"low_recommendation_high_volume": result.table.head(20)},
        )
        (out_dir / "interpretation_low_recommendation.txt").write_text(interpretation, encoding="utf-8")

    return result, interpretation


def run_brand_analysis(comments_meta: pd.DataFrame, out_dir: Path, category1: str | None,
                        category2: str | None, min_reviews_per_brand: float, with_interpretation: bool):
    result = brand_recommendation_breakdown(
        comments_meta, category1=category1, category2=category2, min_reviews_per_brand=min_reviews_per_brand,
    )
    out_path = out_dir / "brand_recommendation_breakdown.csv"
    result.table.to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info("brand_recommendation_breakdown: %d brands -> %s", len(result.table), out_path)

    interpretation = None
    if with_interpretation and not result.table.empty:
        interpretation = _interpret(
            "بازخورد کاربران درباره‌ی برندهای اصلی این دسته چه تفاوتی دارد؟",
            {"brand_recommendation_breakdown": result.table.head(20)},
        )
        (out_dir / "interpretation_brand_analysis.txt").write_text(interpretation, encoding="utf-8")

    return result, interpretation


def run_negative_keywords(comments: pd.DataFrame, out_dir: Path, top_n: int, with_interpretation: bool,
                           max_document_frequency: float):
    result = negative_keyword_analysis(comments, top_n=top_n, max_document_frequency=max_document_frequency)
    out_path = out_dir / "negative_keywords.csv"
    result.table.to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info("negative_keyword_analysis: %d/%d reviews had disadvantage text -> %s",
              result.n_reviews_with_text, result.n_reviews_analyzed, out_path)

    interpretation = None
    if with_interpretation and not result.table.empty:
        interpretation = _interpret(
            "پرتکرارترین شکایت‌ها و ویژگی‌هایی که کاربران از آن ناراضی‌اند چیست؟",
            {"negative_keywords": result.table.head(30)},
        )
        (out_dir / "interpretation_negative_keywords.txt").write_text(interpretation, encoding="utf-8")

    return result, interpretation


def _interpret(question: str, tables: dict[str, pd.DataFrame]) -> str:
    from src.llm_client import call_llm  # فقط اینجا import می‌شود تا بدون کلید API هم بقیه‌ی سیستم کار کند

    payload = {name: df.to_dict(orient="records") for name, df in tables.items()}
    user = f"سؤال مدیر: {question}\n\nجدول‌ها:\n{json.dumps(payload, ensure_ascii=False, default=str)}"
    return call_llm(INTERPRET_SYSTEM, user, purpose="analytics_interpret", max_tokens=600)


def main():
    ap = argparse.ArgumentParser(description="بخش ۴: تحلیل سطح دسته برای مدیران فروشگاه")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="reports")

    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--eda", action="store_true")
    ap.add_argument("--low-recommendation", action="store_true")
    ap.add_argument("--brand-analysis", action="store_true")
    ap.add_argument("--negative-keywords", action="store_true")

    ap.add_argument("--category1", default=None)
    ap.add_argument("--category2", default=None)
    ap.add_argument("--min-reviews", type=float, default=None,
                     help="آستانه‌ی «حجم نظر بالا»؛ اگر ندهید از صدک ۷۵ام توزیع محاسبه می‌شود")
    ap.add_argument("--high-volume-percentile", type=float, default=0.75)
    ap.add_argument("--min-reviews-per-brand", type=float, default=30.0)
    ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument("--max-document-frequency", type=float, default=0.8,
                     help="حذف خودکار کلماتی که در بیش از این سهم از نظرات ظاهر می‌شوند (۱.۰ = غیرفعال)")
    ap.add_argument("--with-interpretation", action="store_true",
                     help="بعد از محاسبه‌ی جدول‌ها، یک تفسیر فارسی از LLM بگیر (هزینه‌ی API دارد)")

    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    products, comments = _load_processed(args.data_dir)
    comments_meta = prepare_comments_with_product_meta(comments, products)

    run_any_specific = args.low_recommendation or args.brand_analysis or args.negative_keywords or args.eda
    if args.run_all or not run_any_specific:
        args.eda = args.low_recommendation = args.brand_analysis = args.negative_keywords = True

    summary: dict = {}

    if args.eda:
        summary["eda"] = run_eda(products, comments, out_dir)

    if args.low_recommendation:
        result, interp = run_low_recommendation(
            comments_meta, out_dir, args.category1, args.category2,
            args.min_reviews, args.high_volume_percentile, args.top_n, args.with_interpretation,
        )
        summary["low_recommendation_high_volume"] = {
            "threshold_used": result.threshold_used,
            "threshold_source": result.threshold_source,
            "n_products_considered": result.n_products_considered,
            "n_products_flagged": result.n_products_flagged,
        }

    if args.brand_analysis:
        result, interp = run_brand_analysis(
            comments_meta, out_dir, args.category1, args.category2,
            args.min_reviews_per_brand, args.with_interpretation,
        )
        summary["brand_recommendation_breakdown"] = {"n_brands": len(result.table)}

    if args.negative_keywords:
        result, interp = run_negative_keywords(comments, out_dir, args.top_n, args.with_interpretation,
                                                 args.max_document_frequency)
        summary["negative_keywords"] = {
            "n_reviews_analyzed": result.n_reviews_analyzed,
            "n_reviews_with_text": result.n_reviews_with_text,
        }

    with open(out_dir / "analytics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log.info("Run complete. Summary: %s", out_dir / "analytics_summary.json")


if __name__ == "__main__":
    main()
