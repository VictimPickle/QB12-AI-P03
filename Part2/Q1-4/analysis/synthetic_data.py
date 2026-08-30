"""
⚠️ فقط برای تست/دمو — بخشی از خط لوله‌ی تولید نیست.

در sandbox فعلی، دسترسی شبکه به huggingface.co مسدود است (کد ۴۰۳ / host_not_allowed)
و فایل خامی هم آپلود نشده، پس امکان اجرای واقعی روی digikala-products.csv /
digikala-comments.csv وجود ندارد. این ماژول داده‌ای با اسکیمای دقیقاً مطابق فایل‌های
اصلی پروژه می‌سازد تا بتوان analysis/eda.py، analysis/manager_analytics.py و
eval/analytics_eval.py را سرتاسر اجرا و تست کرد.

هیچ‌کدام از src/analytics_agent.py یا analysis/manager_analytics.py این فایل را
import نمی‌کنند؛ فقط eval/analytics_eval.py (برای smoke test) و اجرای دستی از آن استفاده می‌کند.
وقتی داده‌ی واقعی در دسترس باشد، کافی‌ست از src/data_prep.py با مسیر CSV واقعی استفاده کنید.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RNG_SEED = 42

BRANDS_BY_QUALITY = {
    # برندهای عمداً "بد" تا تحلیل بتواند تفاوت واقعی بین برندها را پیدا کند
    "برند_الف": 0.85, "برند_ب": 0.80, "برند_ج": 0.45, "برند_د": 0.75,
    "برند_ه": 0.30, "برند_و": 0.78, "برند_ز": 0.82, "برند_ح": 0.55,
}
CATEGORY1_OPTIONS = ["کیف و کفش", "لوازم آشپزخانه", "پوشاک"]
CATEGORY2_OPTIONS = {
    "کیف و کفش": ["کیف دستی", "کفش ورزشی", "کوله پشتی"],
    "لوازم آشپزخانه": ["قابلمه", "چایی‌ساز", "سرخ‌کن"],
    "پوشاک": ["تی‌شرت", "شلوار", "ژاکت"],
}

# عبارات نکات منفی که عمداً کاشته می‌شوند تا کیفیت استخراج کلمات کلیدی قابل اعتبارسنجی باشد
NEGATIVE_PHRASES = [
    "کیفیت بسته بندی خیلی بد بود و جعبه آسیب دیده بود",
    "دوام محصول کم است بعد از یک هفته خراب شد",
    "رنگ محصول با عکس سایت خیلی فرق داشت",
    "قیمت نسبت به کیفیت واقعا گرون است",
    "زمان ارسال طولانی بود و دیر رسید",
    "جنس پارچه نازک و بی کیفیت است",
    "سایز بندی اصلا درست نبود و کوچک بود",
]
POSITIVE_ADV_PHRASES = [
    "کیفیت ساخت عالی بود و از خریدم راضی‌ام",
    "بسته بندی مرتب و سریع رسید",
    "جنس محصول خیلی خوب و با دوام است",
    "دقیقا مطابق عکس سایت بود",
]


def _rng(seed: int = RNG_SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_products(n_products: int = 400, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = _rng(seed)
    brands = list(BRANDS_BY_QUALITY.keys())

    rows = []
    for pid in range(1, n_products + 1):
        cat1 = rng.choice(CATEGORY1_OPTIONS)
        cat2 = rng.choice(CATEGORY2_OPTIONS[cat1])
        brand = rng.choice(brands)
        rows.append({
            "id": pid,
            "title_fa": f"{cat2} {brand} مدل {pid}",
            "Rate": round(float(rng.uniform(2.5, 5.0)), 1),
            "Rate_cnt": int(rng.integers(0, 500)),
            "Category1": cat1,
            "Category2": cat2,
            "Brand": brand,
            "Price": int(rng.integers(100_000, 20_000_000)),
            "Seller": f"فروشنده_{int(rng.integers(1, 30))}",
            "Is_Fake": bool(rng.random() < 0.03),
            "min_price_last_month": int(rng.integers(90_000, 19_000_000)),
            "sub_category": cat1,
        })
    df = pd.DataFrame(rows)

    # مقادیر گمشده‌ی عمدی برای تست منطق پاک‌سازی/EDA
    missing_idx = rng.choice(df.index, size=int(0.02 * len(df)), replace=False)
    df.loc[missing_idx, "Brand"] = None
    return df


def generate_comments(products: pd.DataFrame, avg_reviews_per_product: int = 15, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = _rng(seed + 1)
    rows = []
    comment_id = 1

    # چند محصول عمداً «حجم نظر بالا + نرخ پیشنهاد پایین» می‌شوند (برای تست تحلیل ۱)
    flagged_products = set(products["id"].sample(n=8, random_state=seed).tolist())

    for _, prod in products.iterrows():
        brand_quality = BRANDS_BY_QUALITY.get(prod["Brand"], 0.6)
        if prod["id"] in flagged_products:
            n_reviews = int(rng.integers(80, 200))
            rec_prob = 0.20
        else:
            n_reviews = max(0, int(rng.poisson(avg_reviews_per_product)))
            rec_prob = brand_quality

        for _ in range(n_reviews):
            roll = rng.random()
            if roll < rec_prob:
                status = "recommended"
                disadv = rng.choice(POSITIVE_ADV_PHRASES) if rng.random() < 0.3 else ""
            elif roll < rec_prob + (1 - rec_prob) * 0.7:
                status = "not_recommended"
                disadv = rng.choice(NEGATIVE_PHRASES)
            else:
                status = "no_idea"
                disadv = rng.choice(NEGATIVE_PHRASES) if rng.random() < 0.4 else ""

            rows.append({
                "id": comment_id,
                "title": "نظر کاربر",
                "body": disadv or "نظر بدون توضیح خاص",
                "created_at": pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 200))),
                "rate": int(rng.integers(1, 6)),
                "recommendation_status": status,
                "is_buyer": bool(rng.random() < 0.85),
                "product_id": prod["id"],
                "advantages": rng.choice(POSITIVE_ADV_PHRASES) if status == "recommended" else "",
                "disadvantages": disadv,
                "likes": int(rng.integers(0, 50)),
                "dislikes": int(rng.integers(0, 10)),
                "seller_title": prod["Seller"],
                "seller_code": f"S{int(rng.integers(1, 30))}",
                "true_to_size_rate": rng.choice(["کوچک", "بزرگ", "مناسب", None]),
            })
            comment_id += 1

    df = pd.DataFrame(rows)

    # چند رکورد خراب عمدی برای تست منطق پاک‌سازی
    dup_rows = df.sample(n=min(10, len(df)), random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)  # id تکراری
    orphan_rows = df.sample(n=5, random_state=seed).copy()
    orphan_rows["product_id"] = -999  # اشاره به محصول ناموجود
    orphan_rows["id"] = range(comment_id, comment_id + len(orphan_rows))
    df = pd.concat([df, orphan_rows], ignore_index=True)

    return df


def generate_synthetic_dataset(n_products: int = 400, avg_reviews_per_product: int = 15,
                                 seed: int = RNG_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    products = generate_products(n_products, seed=seed)
    comments = generate_comments(products, avg_reviews_per_product=avg_reviews_per_product, seed=seed)
    return products, comments
