"""
تحلیل اکتشافی داده (EDA) برای بخش ۴.

هدف این ماژول این است که آستانه‌های استفاده‌شده در manager_analytics.py (مثل این‌که
"تعداد نظر زیاد" یعنی چند نظر) بر پایه‌ی توزیع واقعی داده انتخاب شوند، نه عدد دلخواه.

خروجی اصلی: یک dict قابل serialize به JSON با آمار توصیفی + چند "candidate threshold"
که manager_analytics.py می‌تواند به‌صورت پیش‌فرض از آن استفاده کند (ولی همیشه قابل override).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    def _fa(text: str) -> str:
        """آماده‌سازی متن فارسی برای نمایش صحیح (راست‌به‌چپ) در matplotlib."""
        return get_display(arabic_reshaper.reshape(text))
except ImportError:  # pragma: no cover - رندر فارسی نمودار اختیاری است، خود تحلیل به آن وابسته نیست
    def _fa(text: str) -> str:
        return text


def schema_validation(products: pd.DataFrame, comments: pd.DataFrame) -> dict:
    """اعتبارسنجی اسکیمای واقعی داده — جدا از یافته‌های آماری سطح-دیتاست (run_full_eda).

    این تابع فرض نمی‌کند داده «کامل» است؛ فقط آنچه واقعاً در فایل‌های داده‌شده مشاهده می‌شود
    را با اسکیمای مستندشده در Project_Description تطبیق می‌دهد و گزارش می‌کند.
    """
    report: dict = {
        "n_products_observed": len(products),
        "n_comments_observed": len(comments),
        "product_columns_present": list(products.columns),
        "comment_columns_present": list(comments.columns),
    }

    # یکپارچگی ارجاعی: comments.product_id -> products.id
    if "product_id" in comments and "id" in products:
        matched = comments["product_id"].isin(products["id"])
        report["referential_integrity"] = {
            "n_matched": int(matched.sum()),
            "n_unmatched": int((~matched).sum()),
            "pct_matched": round(float(matched.mean() * 100), 2) if len(comments) else None,
            "note": (
                "اگر این نمونه، زیرمجموعه‌ی مشترک از یک join نباشد (بلکه دو نمونه‌ی مستقل از دو "
                "جدول)، درصد تطابق پایین انتظار می‌رود و نباید به‌عنوان کیفیت داده‌ی کل دیتاست تفسیر شود."
            ),
        }

    # مقیاس Rate محصول در برابر rate نظر — این دو مفهوم متفاوت‌اند و نباید با هم اشتباه شوند
    if "Rate" in products:
        rate_min, rate_max = products["Rate"].min(), products["Rate"].max()
        if pd.notna(rate_max) and rate_max > 5:
            scale_hint = "به احتمال زیاد مقیاس ۰ تا ۱۰۰ (شبیه درصد رضایت)، نه ستاره‌ی ۰ تا ۵"
        elif pd.notna(rate_max):
            scale_hint = "با داده‌ی فعلی نمی‌توان قطعی گفت؛ در بازه‌ی ۰ تا ۵ قرار دارد که می‌تواند ستاره‌ای باشد"
        else:
            scale_hint = "داده‌ی کافی برای تشخیص مقیاس موجود نیست"
        report["products_Rate_scale"] = {
            "observed_min": float(rate_min) if pd.notna(rate_min) else None,
            "observed_max": float(rate_max) if pd.notna(rate_max) else None,
            "scale_hint": scale_hint,
            "note": "این مقیاس مجزا از comments.recommendation_status است و نباید برای محاسبه‌ی نرخ پیشنهاد استفاده شود.",
        }
    if "rate" in comments:
        report["comments_rate_range"] = {
            "observed_min": float(comments["rate"].min()) if comments["rate"].notna().any() else None,
            "observed_max": float(comments["rate"].max()) if comments["rate"].notna().any() else None,
        }

    if "Rate_cnt" in products:
        report["Rate_cnt_describe"] = products["Rate_cnt"].describe().to_dict()

    if "Is_Fake" in products:
        report["Is_Fake_dtype"] = str(products["Is_Fake"].dtype)
        report["Is_Fake_unique_values"] = [str(v) for v in products["Is_Fake"].dropna().unique().tolist()]

    if "Category2" in products:
        report["Category2_missing_pct"] = round(float(products["Category2"].isna().mean() * 100), 2)

    if "is_buyer" in comments:
        report["is_buyer_distribution"] = {
            str(k): int(v) for k, v in comments["is_buyer"].value_counts(dropna=False).to_dict().items()
        }

    if "recommendation_status" in comments:
        report["recommendation_status_distribution_observed"] = {
            str(k): int(v) for k, v in comments["recommendation_status"].value_counts(dropna=False).to_dict().items()
        }

    if "true_to_size_rate" in comments:
        report["true_to_size_rate_unique_observed"] = [
            str(v) for v in comments["true_to_size_rate"].dropna().unique().tolist()
        ]
        report["true_to_size_rate_missing_pct"] = round(
            float(comments["true_to_size_rate"].isna().mean() * 100), 2
        )

    for col in ("advantages", "disadvantages"):
        if col in comments:
            n_missing = int(comments[col].isna().sum())
            non_null = comments[col].dropna().astype(str)
            n_bracket_like = int(non_null.str.match(r"^\s*\[.*\]\s*$").sum())
            report[f"{col}_format"] = {
                "n_missing": n_missing,
                "n_bracket_list_like": n_bracket_like,
                "n_plain_string": int(len(non_null) - n_bracket_like),
            }

    if "created_at" in comments:
        sample_vals = comments["created_at"].dropna().astype(str).head(5).tolist()
        report["created_at_format"] = {
            "sample_values": sample_vals,
            "note": (
                "این مقادیر رشته‌ی تاریخ شمسی/جلالی فارسی هستند (مثل «۲۳ شهریور ۱۴۰۲»)، نه تاریخ میلادی. "
                "pd.to_datetime بدون تبدیل صریح جلالی->میلادی همه را NaT می‌کند."
            ),
        }

    return report


def profile_products(products: pd.DataFrame) -> dict:
    n = len(products)
    missing = {c: int(products[c].isna().sum()) for c in products.columns}
    profile = {
        "n_products": n,
        "missing_counts": missing,
        "missing_pct": {c: round(v / n * 100, 2) if n else 0.0 for c, v in missing.items()},
        "n_brands": int(products["Brand"].nunique()) if "Brand" in products else None,
        "n_category1": int(products["Category1"].nunique()) if "Category1" in products else None,
        "n_category2": int(products["Category2"].nunique()) if "Category2" in products else None,
    }
    if "Price" in products:
        profile["price_stats"] = products["Price"].describe().to_dict()
    if "Is_Fake" in products:
        profile["pct_fake"] = round(float(products["Is_Fake"].fillna(False).astype(bool).mean() * 100), 2)
    return profile


def profile_comments(comments: pd.DataFrame) -> dict:
    n = len(comments)
    missing = {c: int(comments[c].isna().sum()) for c in comments.columns}
    profile = {
        "n_comments": n,
        "n_unique_products_reviewed": int(comments["product_id"].nunique()) if "product_id" in comments else None,
        "missing_counts": missing,
        "missing_pct": {c: round(v / n * 100, 2) if n else 0.0 for c, v in missing.items()},
    }
    if "recommendation_status" in comments:
        vc = comments["recommendation_status"].value_counts(dropna=False)
        profile["recommendation_status_distribution"] = vc.to_dict()
        profile["recommendation_status_pct"] = (vc / n * 100).round(2).to_dict()
    return profile


def reviews_per_product_stats(comments: pd.DataFrame) -> dict:
    counts = comments.groupby("product_id").size()
    percentiles = counts.quantile([0.5, 0.75, 0.90, 0.95, 0.99]).to_dict()
    return {
        "count_series_describe": counts.describe().to_dict(),
        "percentiles": {f"p{int(k*100)}": float(v) for k, v in percentiles.items()},
        "n_products_with_1_review": int((counts == 1).sum()),
        "n_products_with_ge_10_reviews": int((counts >= 10).sum()),
    }


def recommendation_rate_by_product_stats(comments: pd.DataFrame) -> dict:
    """توزیع نرخ پیشنهاد در سطح محصول — برای دیدن این‌که چقدر محصولات کم‌نظر نرخ‌های افراطی (۰٪ یا ۱۰۰٪) دارند."""
    grp = comments.groupby("product_id")["recommendation_status"]
    rate = grp.apply(lambda s: (s == "recommended").mean())
    n_reviews = grp.size()

    extreme_low_review = ((n_reviews <= 3) & ((rate == 0) | (rate == 1))).sum()
    return {
        "rate_describe": rate.describe().to_dict(),
        "n_products_with_extreme_rate_and_le_3_reviews": int(extreme_low_review),
        "note": (
            f"{int(extreme_low_review)} محصول با ۳ نظر یا کمتر نرخ پیشنهاد ۰٪ یا ۱۰۰٪ دارند؛ "
            "این نمونه‌ها برای رتبه‌بندی مستقیم بر اساس نرخ خام قابل اعتماد نیستند و باید با "
            "روشی مثل Wilson score تعدیل شوند."
        ),
    }


def disadvantage_length_stats(comments: pd.DataFrame, col: str = "disadvantages") -> dict:
    lengths = comments[col].fillna("").astype(str).str.len()
    return {
        "length_describe": lengths.describe().to_dict(),
        "pct_empty": round(float((lengths == 0).mean() * 100), 2),
    }


def suggest_thresholds(comments: pd.DataFrame) -> dict:
    """آستانه‌های پیشنهادی بر اساس توزیع واقعی داده (نه عدد دلخواه)."""
    rev_stats = reviews_per_product_stats(comments)
    p75 = rev_stats["percentiles"]["p75"]
    p90 = rev_stats["percentiles"]["p90"]
    brand_counts = comments.groupby("Brand").size() if "Brand" in comments else None
    brand_p50 = float(brand_counts.median()) if brand_counts is not None and len(brand_counts) else None

    return {
        "high_volume_review_threshold": {
            "value": float(p75),
            "reasoning": (
                "صدک ۷۵ام تعداد نظر در سطح محصول. محصولاتی که در این صدک یا بالاتر قرار دارند "
                "«حجم نظر بالا» تلقی می‌شوند؛ این تعریف نسبی است و با تغییر داده به‌روز می‌شود."
            ),
        },
        "very_high_volume_review_threshold": {
            "value": float(p90),
            "reasoning": "صدک ۹۰ام؛ به عنوان آستانه‌ی جایگزین سخت‌گیرانه‌تر پیشنهاد می‌شود.",
        },
        "min_reviews_for_reliable_product_rate": {
            "value": 10.0,
            "reasoning": (
                "قاعده‌ی رایج آماری (rule of thumb): برای این‌که تخمین نسبت با فاصله‌ی اطمینان قابل‌قبول همراه "
                "باشد، حداقل ~۱۰ مشاهده لازم است. زیر این آستانه، Wilson lower bound به‌جای نرخ خام گزارش می‌شود."
            ),
        },
        "min_reviews_per_brand": {
            "value": float(brand_p50) if brand_p50 else 30.0,
            "reasoning": (
                "میانه‌ی تعداد نظر به ازای برند. برندهای زیر میانه به عنوان «داده‌ی کم» علامت‌گذاری می‌شوند "
                "نه این‌که حذف شوند."
                if brand_p50 else "داده‌ی برند کافی برای EDA موجود نبود؛ مقدار پیش‌فرض محافظه‌کارانه استفاده شد."
            ),
        },
    }


def run_schema_validation(products: pd.DataFrame, comments: pd.DataFrame, out_dir: str | Path = "reports") -> dict:
    """گزارش اعتبارسنجی اسکیما را جدا از eda_summary.json ذخیره می‌کند (طبق تفکیک خواسته‌شده در پروژه:
    schema validation در برابر sample/full-dataset findings)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = schema_validation(products, comments)
    with open(out_dir / "schema_validation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log.info("Schema validation written to %s", out_dir / "schema_validation.json")
    return report


def run_full_eda(products: pd.DataFrame, comments: pd.DataFrame, out_dir: str | Path = "reports") -> dict:
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "products": profile_products(products),
        "comments": profile_comments(comments),
        "reviews_per_product": reviews_per_product_stats(comments),
        "recommendation_rate_by_product": recommendation_rate_by_product_stats(comments),
        "disadvantage_text_length": disadvantage_length_stats(comments),
        "suggested_thresholds": suggest_thresholds(comments),
    }

    _plot_reviews_per_product(comments, fig_dir / "reviews_per_product_hist.png")
    _plot_recommendation_status(comments, fig_dir / "recommendation_status_dist.png")
    if "Brand" in comments:
        _plot_reviews_per_brand(comments, fig_dir / "reviews_per_brand_top20.png")

    with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    log.info("EDA summary written to %s", out_dir / "eda_summary.json")
    return summary


def _plot_reviews_per_product(comments: pd.DataFrame, out_path: Path):
    counts = comments.groupby("product_id").size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(counts.clip(upper=counts.quantile(0.99)), bins=40, color="#3d7ea6")
    ax.set_title(_fa("توزیع تعداد نظر به ازای هر محصول (صدک ۹۹ کلیپ شده)"))
    ax.set_xlabel(_fa("تعداد نظر"))
    ax.set_ylabel(_fa("تعداد محصول"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_recommendation_status(comments: pd.DataFrame, out_path: Path):
    vc = comments["recommendation_status"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([_fa(str(x)) for x in vc.index], vc.values, color="#3d7ea6")
    ax.set_title(_fa("توزیع وضعیت پیشنهاد خرید"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_reviews_per_brand(comments: pd.DataFrame, out_path: Path, top_n: int = 20):
    vc = comments["Brand"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([_fa(str(x)) for x in vc.index][::-1], vc.values[::-1], color="#3d7ea6")
    ax.set_title(_fa(f"{top_n} برند برتر بر اساس تعداد نظر"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
