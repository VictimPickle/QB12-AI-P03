"""
بخش اول: بارگذاری، پاک‌سازی و نمونه‌گیری داده‌ی خام دیجی‌کالا.

این ماژول عمداً "تصمیم‌گیرنده" نیست: توابع، گزینه‌های پاک‌سازی را پارامتریک می‌کنند
تا در نوت‌بوک EDA بتوانید قبل از اعمال، اثر هرکدام را روی توزیع داده بررسی کنید.
هر پیش‌فرض زیر باید در گزارش نهایی توجیه شود.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from analysis.text_normalize import parse_bracket_list_field

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PRODUCT_DTYPES = {
    "id": "int64",
    "title_fa": "string",
    "Category1": "category",
    "Category2": "category",
    "Brand": "category",
    "Seller": "category",
    "sub_category": "category",
}

COMMENT_DTYPES = {
    "id": "int64",
    "product_id": "int64",
    "recommendation_status": "category",
    "is_buyer": "boolean",
}


def load_products(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    for col, dtype in PRODUCT_DTYPES.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype, errors="ignore")
    log.info("Loaded products: %s rows, %s cols", *df.shape)
    return df


def load_comments(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    for col, dtype in COMMENT_DTYPES.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype, errors="ignore")

    if "created_at" in df.columns:
        # نکته‌ی مهم: created_at رشته‌ی تاریخ شمسی/جلالی فارسی است (مثل "23 شهریور 1402")،
        # نه تاریخ میلادی. pd.to_datetime روی این فرمت شکست می‌خورد و همه‌چیز را بی‌سروصدا NaT
        # می‌کند (این باگ با بررسی نمونه‌ی واقعی x.csv کشف شد: هر ۵ نمونه به NaT تبدیل می‌شدند).
        # چون تبدیل صحیح جلالی->میلادی به کتابخانه‌ی اضافی (jdatetime) و نگاشت نام ماه‌های فارسی
        # نیاز دارد که خارج از محدوده‌ی بخش ۴ است، رشته‌ی خام را دست‌نخورده نگه می‌داریم تا داده
        # بی‌سروصدا از بین نرود؛ تبدیل واقعی باید به‌صورت جداگانه پیاده‌سازی و مستند شود.
        df["created_at_raw"] = df["created_at"].astype(str)

    log.info("Loaded comments: %s rows, %s cols", *df.shape)
    return df


def _record_stage(report: list[dict] | None, stage: str, description: str, before: int, after: int):
    removed = before - after
    log.info("%s: %d -> %d rows (-%d)", stage, before, after, removed)
    if report is not None:
        report.append({
            "stage": stage,
            "description": description,
            "rows_before": before,
            "rows_after": after,
            "rows_removed": removed,
        })


def clean_products(df: pd.DataFrame, min_rate_cnt: int = 0, drop_fake: bool = False,
                    report: list[dict] | None = None) -> pd.DataFrame:
    """پاک‌سازی پایه‌ی محصولات. مقادیر پیش‌فرض محافظه‌کارانه هستند؛ آستانه‌ها را با EDA تنظیم کنید.

    اگر لیست `report` داده شود، تعداد رکورد حذف‌شده در *هر* مرحله (نه فقط قبل/بعد کل) به آن append می‌شود
    تا بشود گزارش داد کدام فیلتر چقدر داده حذف کرده.
    """
    n0 = len(df)

    df = df.drop_duplicates(subset=["id"])
    _record_stage(report, "products.drop_duplicate_id", "حذف رکوردهای با id تکراری", n0, len(df))

    n1 = len(df)
    df = df[df["title_fa"].notna() & (df["title_fa"].str.strip() != "")]
    _record_stage(report, "products.drop_empty_title", "حذف محصولات بدون عنوان", n1, len(df))

    if "Price" in df.columns:
        n2 = len(df)
        df = df[df["Price"].isna() | (df["Price"] >= 0)]
        _record_stage(report, "products.drop_negative_price", "حذف قیمت منفی/نامعتبر", n2, len(df))

    if drop_fake and "Is_Fake" in df.columns:
        n3 = len(df)
        df = df[~df["Is_Fake"].fillna(False).astype(bool)]
        _record_stage(report, "products.drop_fake", "حذف محصولات علامت‌خورده به‌عنوان تقلبی", n3, len(df))

    if "Rate_cnt" in df.columns and min_rate_cnt:
        n4 = len(df)
        df = df[df["Rate_cnt"].fillna(0) >= min_rate_cnt]
        _record_stage(report, "products.min_rate_cnt", f"حذف محصولات با Rate_cnt < {min_rate_cnt}", n4, len(df))

    log.info("clean_products TOTAL: %d -> %d rows", n0, len(df))
    return df.reset_index(drop=True)


def clean_comments(df: pd.DataFrame, min_body_len: int = 3, report: list[dict] | None = None) -> pd.DataFrame:
    n0 = len(df)

    df = df.drop_duplicates(subset=["id"])
    _record_stage(report, "comments.drop_duplicate_id", "حذف نظرات با id تکراری", n0, len(df))

    # advantages/disadvantages در داده‌ی واقعی به‌صورت رشته‌ی سریالایز‌شده‌ی لیست پایتون هستند
    # (مثلاً "['بسته بندی جالبی نداشت']")، نه جمله‌ی معمولی. اینجا صریحاً پارس می‌شوند و نوع
    # پردازش هر رکورد شمارش و در گزارش ثبت می‌شود تا کیفیت پارس شفاف باشد.
    for col in ("advantages", "disadvantages"):
        if col not in df.columns:
            continue
        parsed = df[col].apply(parse_bracket_list_field)
        df[col] = parsed.apply(lambda t: t[0])
        parse_types = parsed.apply(lambda t: t[1])
        counts = parse_types.value_counts().to_dict()
        log.info("parse_bracket_list_field(%s): %s", col, counts)
        if report is not None:
            report.append({
                "stage": f"comments.parse_{col}",
                "description": f"نوع پردازش هر رکورد ستون {col} (missing/empty_list/parsed_list/plain_string/malformed_fallback)",
                "rows_before": len(df),
                "rows_after": len(df),
                "rows_removed": 0,
                "parse_type_counts": counts,
            })

    text_cols = [c for c in ["title", "body", "advantages", "disadvantages"] if c in df.columns]
    for c in text_cols:
        df[c] = df[c].fillna("").astype(str).str.strip()

    n1 = len(df)
    has_text = (df[text_cols].apply(lambda s: s.str.len()).sum(axis=1) >= min_body_len) if text_cols else True
    df = df[has_text]
    _record_stage(report, "comments.drop_empty_text",
                  f"حذف نظراتی که مجموع طول متن (title+body+advantages+disadvantages) کمتر از {min_body_len} است",
                  n1, len(df))

    if "recommendation_status" in df.columns:
        df["recommendation_status"] = (
            df["recommendation_status"].astype(str).str.strip().str.lower().replace({"nan": "no_idea"})
        )

    log.info("clean_comments TOTAL: %d -> %d rows", n0, len(df))
    return df.reset_index(drop=True)


def build_joined_sample(products: pd.DataFrame, comments: pd.DataFrame, n_products: int | None = None,
                          seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """نمونه‌گیری قابل‌تکرار برای توسعه/دیباگ سریع (اجباری نیست، برای کاهش هزینه‌ی محاسباتی)."""
    if n_products:
        sampled_ids = products["id"].drop_duplicates().sample(n=min(n_products, len(products)), random_state=seed)
        products = products[products["id"].isin(sampled_ids)]
        comments = comments[comments["product_id"].isin(sampled_ids)]
    return products.reset_index(drop=True), comments.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", required=True)
    ap.add_argument("--comments", required=True)
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--sample-products", type=int, default=None,
                     help="برای توسعه‌ی سریع، فقط N محصول تصادفی و نظرات مربوطه را نگه دار")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaning_report: list[dict] = []

    products = clean_products(load_products(args.products), report=cleaning_report)
    comments = clean_comments(load_comments(args.comments), report=cleaning_report)

    # فقط نظراتی که به محصول موجود اشاره دارند نگه داشته می‌شوند
    n_before_orphan = len(comments)
    comments = comments[comments["product_id"].isin(products["id"])]
    n_after_orphan = len(comments)
    match_pct = round(n_after_orphan / n_before_orphan * 100, 2) if n_before_orphan else None
    _record_stage(cleaning_report, "comments.drop_orphan_product_id",
                  "حذف نظراتی که به product_id ناموجود در جدول محصولات اشاره دارند",
                  n_before_orphan, n_after_orphan)
    log.info("Referential integrity (comments.product_id -> products.id): %s%% matched (%d/%d)",
              match_pct, n_after_orphan, n_before_orphan)

    if args.sample_products:
        n_before_sample = (len(products), len(comments))
        products, comments = build_joined_sample(products, comments, n_products=args.sample_products)
        log.info("Dev sampling: products %d -> %d, comments %d -> %d",
                 n_before_sample[0], len(products), n_before_sample[1], len(comments))

    products.to_parquet(out_dir / "products.parquet", index=False)
    comments.to_parquet(out_dir / "comments.parquet", index=False)

    with open(out_dir / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, ensure_ascii=False, indent=2)

    log.info("Saved processed data to %s", out_dir)
    log.info("Cleaning report saved to %s", out_dir / "cleaning_report.json")


if __name__ == "__main__":
    main()
