"""
سه تحلیل اصلی بخش ۴، مستقل از هر LLM/embedding/retrieval.

اصل طراحی: منبع حقیقت خروجی‌های عددی همیشه pandas/numpy است. LLM (در analytics_agent.py)
فقط اجازه دارد این خروجی‌ها را به فارسی روان تفسیر کند، نه این‌که عددی تولید کند.

نکته‌ی آماری کلیدی: از Wilson score lower bound برای رتبه‌بندی نرخ‌های پیشنهاد استفاده می‌شود،
نه نرخ خام. دلیل: محصول با ۲ نظر و نرخ ۱۰۰٪ نباید بالاتر از محصولی با ۵۰۰ نظر و نرخ ۹۰٪ رتبه
بگیرد. Wilson lower bound این عدم‌قطعیت نمونه‌ی کوچک را با فاصله‌ی اطمینان تعدیل می‌کند.
مرجع: Wilson, E.B. (1927), "Probable Inference, the Law of Succession, and Statistical Inference".
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis.text_normalize import parse_bracket_list_field, tokenize

log = logging.getLogger(__name__)

REQUIRED_COMMENT_COLS = {"id", "product_id", "recommendation_status"}
REQUIRED_PRODUCT_COLS = {"id"}


# ---------------------------------------------------------------------------
# آماره‌ی پایه: Wilson score interval
# ---------------------------------------------------------------------------

def wilson_score_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """بازه‌ی اطمینان Wilson برای یک نسبت دوجمله‌ای. برمی‌گرداند (lower_bound, upper_bound).

    z=1.96 معادل فاصله‌ی اطمینان ۹۵٪ است. برای n=0 بازه‌ی (0, 0) برگردانده می‌شود
    (نه undefined) چون در این پروژه به‌جای حذف، محصولات بدون نظر باید صراحتاً «بدون داده» علامت بخورند.
    """
    if n == 0:
        return 0.0, 0.0
    p_hat = successes / n
    denom = 1 + z**2 / n
    center = p_hat + z**2 / (2 * n)
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n)
    lower = (center - margin) / denom
    upper = (center + margin) / denom
    return max(0.0, lower), min(1.0, upper)


def wilson_lower_bound(successes: int, n: int, z: float = 1.96) -> float:
    return wilson_score_interval(successes, n, z)[0]


# ---------------------------------------------------------------------------
# آماده‌سازی: الحاق متادیتای محصول به نظرات با نام‌گذاری بدون تداخل
# ---------------------------------------------------------------------------

def prepare_comments_with_product_meta(comments: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """نظرات را با متادیتای محصول (برند/دسته/قیمت) الحاق می‌کند.

    نکته‌ی مهم: هم comments و هم products ستون `id` دارند (شناسه‌ی نظر و شناسه‌ی محصول)
    که در صورت merge ساده با هم تداخل پیدا می‌کنند. اینجا صریحاً قبل از join تغییر نام می‌دهیم
    تا هیچ ابهامی باقی نماند.
    """
    missing_c = REQUIRED_COMMENT_COLS - set(comments.columns)
    missing_p = REQUIRED_PRODUCT_COLS - set(products.columns)
    if missing_c:
        raise ValueError(f"ستون‌های لازم در comments موجود نیست: {missing_c}")
    if missing_p:
        raise ValueError(f"ستون‌های لازم در products موجود نیست: {missing_p}")

    products_renamed = products.rename(columns={"id": "product_id"})
    product_meta_cols = [c for c in ["product_id", "title_fa", "Brand", "Category1", "Category2", "Price"]
                         if c in products_renamed.columns]

    merged = comments.rename(columns={"id": "comment_id"}).merge(
        products_renamed[product_meta_cols], on="product_id", how="left", validate="many_to_one",
        indicator="_merge_source",
    )

    n_unmatched = int((merged["_merge_source"] == "left_only").sum())
    merged = merged.drop(columns=["_merge_source"])
    merged.attrs["n_comments_without_matching_product"] = n_unmatched
    merged.attrs["pct_comments_without_matching_product"] = (
        round(n_unmatched / len(merged) * 100, 2) if len(merged) else None
    )
    if n_unmatched:
        log.warning("%d/%d comments (%.1f%%) have no matching product_id in products.id",
                    n_unmatched, len(merged), merged.attrs["pct_comments_without_matching_product"])
    return merged


def _apply_category_filter(df: pd.DataFrame, category1: str | None, category2: str | None) -> pd.DataFrame:
    if category1 and "Category1" in df:
        df = df[df["Category1"].astype(str).str.contains(category1, case=False, na=False)]
    if category2 and "Category2" in df:
        df = df[df["Category2"].astype(str).str.contains(category2, case=False, na=False)]
    return df


# ---------------------------------------------------------------------------
# تحلیل ۱: حجم نظر بالا اما نرخ پیشنهاد پایین
# ---------------------------------------------------------------------------

@dataclass
class LowRecommendationResult:
    table: pd.DataFrame
    threshold_used: float
    threshold_source: str
    n_products_considered: int
    n_products_flagged: int


def low_recommendation_high_volume(
    comments_with_meta: pd.DataFrame,
    category1: str | None = None,
    category2: str | None = None,
    min_reviews: float | None = None,
    high_volume_percentile: float = 0.75,
    top_n: int = 30,
) -> LowRecommendationResult:
    """محصولاتی با تعداد نظر زیاد اما نرخ پیشنهاد پایین (بر اساس Wilson lower bound).

    اگر min_reviews داده نشود، از صدک `high_volume_percentile` توزیع "تعداد نظر به ازای محصول"
    در همان زیرمجموعه (دسته‌ی فیلترشده) استفاده می‌شود — یعنی آستانه به‌صورت خودکار و
    مبتنی بر داده تعیین می‌شود، نه یک عدد ثابت دلخواه.
    """
    sub = _apply_category_filter(comments_with_meta, category1, category2)
    if sub.empty:
        return LowRecommendationResult(pd.DataFrame(), 0.0, "no_data", 0, 0)

    counts_per_product = sub.groupby("product_id").size()

    if min_reviews is None:
        threshold_used = float(counts_per_product.quantile(high_volume_percentile))
        threshold_source = f"data-derived: p{int(high_volume_percentile*100)} of reviews-per-product in this scope"
    else:
        threshold_used = float(min_reviews)
        threshold_source = "user-provided"

    grp = sub.groupby("product_id").agg(
        title_fa=("title_fa", "first"),
        Brand=("Brand", "first"),
        Category1=("Category1", "first"),
        Category2=("Category2", "first"),
        n_reviews=("comment_id", "count"),
        n_recommended=("recommendation_status", lambda s: (s == "recommended").sum()),
        n_not_recommended=("recommendation_status", lambda s: (s == "not_recommended").sum()),
        n_no_idea=("recommendation_status", lambda s: (s == "no_idea").sum()),
    )
    grp["pct_recommended"] = grp["n_recommended"] / grp["n_reviews"]
    grp["wilson_lower_bound"] = grp.apply(
        lambda r: wilson_lower_bound(int(r["n_recommended"]), int(r["n_reviews"])), axis=1
    )

    high_volume = grp[grp["n_reviews"] >= threshold_used].sort_values("wilson_lower_bound").head(top_n)

    return LowRecommendationResult(
        table=high_volume.reset_index(),
        threshold_used=threshold_used,
        threshold_source=threshold_source,
        n_products_considered=len(grp),
        n_products_flagged=len(high_volume),
    )


# ---------------------------------------------------------------------------
# تحلیل ۲: مقایسه‌ی برندها
# ---------------------------------------------------------------------------

@dataclass
class BrandBreakdownResult:
    table: pd.DataFrame
    min_reviews_per_brand: float


def brand_recommendation_breakdown(
    comments_with_meta: pd.DataFrame,
    category1: str | None = None,
    category2: str | None = None,
    min_reviews_per_brand: float = 30.0,
) -> BrandBreakdownResult:
    """آمار سطح نظر و سطح محصول را به‌صورت جدا برای هر برند گزارش می‌کند تا تجمیع گمراه‌کننده رخ ندهد."""
    sub = _apply_category_filter(comments_with_meta, category1, category2)
    if sub.empty or "Brand" not in sub:
        return BrandBreakdownResult(pd.DataFrame(), min_reviews_per_brand)

    review_level = sub.groupby("Brand").agg(
        n_reviews=("comment_id", "count"),
        n_recommended=("recommendation_status", lambda s: (s == "recommended").sum()),
        n_not_recommended=("recommendation_status", lambda s: (s == "not_recommended").sum()),
        n_no_idea=("recommendation_status", lambda s: (s == "no_idea").sum()),
    )
    product_level = sub.groupby("Brand")["product_id"].nunique().rename("n_products")

    table = review_level.join(product_level)
    table["pct_recommended"] = table["n_recommended"] / table["n_reviews"]
    bounds = table.apply(
        lambda r: wilson_score_interval(int(r["n_recommended"]), int(r["n_reviews"])), axis=1
    )
    table["wilson_lower_bound"] = [b[0] for b in bounds]
    table["wilson_upper_bound"] = [b[1] for b in bounds]
    table["reliable_sample"] = table["n_reviews"] >= min_reviews_per_brand

    table = table.sort_values("n_reviews", ascending=False)
    return BrandBreakdownResult(table.reset_index(), min_reviews_per_brand)


# ---------------------------------------------------------------------------
# تحلیل ۳: کلمات کلیدی منفی
# ---------------------------------------------------------------------------

@dataclass
class NegativeKeywordResult:
    table: pd.DataFrame
    n_reviews_analyzed: int
    n_reviews_with_text: int
    methodology_notes: str


METHODOLOGY_NOTES = (
    "روش: ابتدا parse_bracket_list_field مقادیر سریالایز‌شده‌ی لیست پایتون (مثل \"['بسته بندی بد بود']\") "
    "را به متن ساده تبدیل می‌کند (fallback امن برای رشته‌های معمولی یا خراب هم دارد). سپس نرمال‌سازی متن "
    "با hazm (یکسان‌سازی حروف عربی/فارسی، حذف تکرار کاراکتر، حذف URL)، توکنایز با hazm.word_tokenize، حذف "
    "stopword (فهرست ۳۸۹ کلمه‌ای hazm + فهرست دامنه‌ای اضافه)، حذف توکن‌های کوتاه‌تر از ۲ حرف و توکن‌های "
    "کاملاً عددی. دو معیار فراوانی گزارش می‌شود: raw_frequency (مجموع تکرار کلمه در همه‌ی نظرات) و "
    "review_frequency (تعداد نظرات متمایزی که حداقل یک‌بار آن کلمه را دارند) — معیار دوم مانع از این می‌شود "
    "که یک نظر با تکرار زیاد یک کلمه نتیجه را منحرف کند. محدودیت: هیچ stemming/lemmatization اعمال نشده، "
    "پس شکل‌های مختلف یک واژه (با پسوند متفاوت) ممکن است جدا شمرده شوند؛ فهرست stopword عمومی است و ممکن "
    "است همه‌ی کلمات پرتکرارِ کم‌اطلاعِ خاصِ این دیتاست را پوشش ندهد."
)


def negative_keyword_analysis(
    comments: pd.DataFrame,
    text_col: str = "disadvantages",
    top_n: int = 30,
    min_token_len: int = 2,
    extra_stopwords: set[str] | None = None,
    max_document_frequency: float | None = 0.80,
    min_docs_for_df_filter: int = 50,
) -> NegativeKeywordResult:
    # اگر comments از قبل توسط src.data_prep.clean_comments پاک‌سازی شده باشد، این ستون از قبل
    # رشته‌ی تمیز است؛ اگر مستقیم روی داده‌ی خام صدا زده شود (مثلاً در تست‌ها)، parse_bracket_list_field
    # صراحتاً رشته‌ی سریالایز‌شده‌ی لیست پایتون را parse می‌کند. این تابع روی متن از قبل تمیز idempotent است.
    parsed = comments[text_col].apply(parse_bracket_list_field)
    texts = parsed.apply(lambda t: t[0])
    has_text = texts.str.strip() != ""
    n_with_text = int(has_text.sum())

    raw_counter: dict[str, int] = {}
    review_counter: dict[str, int] = {}

    for text in texts[has_text]:
        tokens = tokenize(text, min_len=min_token_len, extra_stopwords=extra_stopwords)
        if not tokens:
            continue
        for tok in tokens:
            raw_counter[tok] = raw_counter.get(tok, 0) + 1
        for tok in set(tokens):
            review_counter[tok] = review_counter.get(tok, 0) + 1

    if not raw_counter:
        return NegativeKeywordResult(pd.DataFrame(), len(comments), n_with_text, METHODOLOGY_NOTES)

    df = pd.DataFrame({
        "keyword": list(raw_counter.keys()),
        "raw_frequency": list(raw_counter.values()),
    })
    df["review_frequency"] = df["keyword"].map(review_counter)
    df["document_frequency"] = df["review_frequency"] / n_with_text
    df["pct_reviews_with_keyword"] = (df["document_frequency"] * 100).round(2)

    # فیلتر Document Frequency: کلماتی که در سهم خیلی بزرگی از نظرات ظاهر می‌شوند (مثل «بسته‌بندی»
    # وقتی در ۹۰٪ نظرات باشد) عملاً دیگر «تمایزدهنده» نیستند و بیشتر شبیه stopword دامنه‌ای عمل
    # می‌کنند. این فیلتر جای stopword دستی را نمی‌گیرد؛ صرفاً خودکار و مبتنی بر توزیع واقعی داده است.
    df_filter_applied = False
    n_removed_by_df_filter = 0
    if (
        max_document_frequency is not None
        and 0 <= max_document_frequency < 1
        and n_with_text >= min_docs_for_df_filter
    ):
        before = len(df)
        df = df[df["document_frequency"] <= max_document_frequency]
        n_removed_by_df_filter = before - len(df)
        df_filter_applied = True

    df = df.sort_values("review_frequency", ascending=False).head(top_n).reset_index(drop=True)

    notes = METHODOLOGY_NOTES
    if df_filter_applied:
        notes += (
            f" فیلتر Document Frequency فعال بود (max_document_frequency={max_document_frequency}، "
            f"حداقل {min_docs_for_df_filter} نظر برای فعال‌سازی لازم بود، n_with_text={n_with_text} کافی بود): "
            f"{n_removed_by_df_filter} کلمه به‌دلیل حضور در بیش از {max_document_frequency*100:.0f}٪ نظرات حذف شدند."
        )
    else:
        reason = (
            "max_document_frequency غیرفعال بود (None یا >=1)" if not (max_document_frequency is not None and 0 <= max_document_frequency < 1)
            else f"تعداد نظرات دارای متن ({n_with_text}) کمتر از حداقل لازم ({min_docs_for_df_filter}) بود"
        )
        notes += f" فیلتر Document Frequency اعمال نشد: {reason}."

    return NegativeKeywordResult(df, len(comments), n_with_text, notes)
