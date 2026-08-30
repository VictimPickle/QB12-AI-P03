"""
نرمال‌سازی و توکنایز متن فارسی برای تحلیل کلمات کلیدی منفی (بخش ۴).

از کتابخانه‌ی hazm استفاده می‌شود چون:
- Normalizer آن کاراکترهای عربی/فارسی (ي/ی، ك/ک)، فاصله‌های نیم‌فاصله، و علائم تکراری را یکدست می‌کند.
- word_tokenize آن برای فارسی مناسب‌تر از split() ساده است (کلمات مرکب، ضمائم متصل و...).
- stopwords_list آن یک فهرست ۳۸۹ کلمه‌ای آماده برای فارسی معیار می‌دهد.

محدودیت‌های این روش (باید در گزارش ذکر شود):
- hazm یک lemmatizer/stemmer کامل هم دارد که اینجا استفاده نشده (برای سادگی و چون روی متن
  محاوره‌ای نظرات کاربران، stemming گاهی کلمات را به‌اشتباه به هم می‌چسباند)؛ در نتیجه شکل‌های
  مختلف یک کلمه (مثلاً «بسته‌بندی» و «بسته بندیش») ممکن است جدا شمرده شوند.
- فهرست stopword عمومی است، نه مخصوص دامنه‌ی تجارت الکترونیک؛ کلماتی مثل «محصول» یا «دیجی‌کالا»
  ممکن است در همه‌ی دسته‌ها پرتکرار و کم‌اطلاع باشند ولی در فهرست hazm نیستند — به همین دلیل
  یک فهرست stopword اضافه (EXTRA_DOMAIN_STOPWORDS) قابل تنظیم در نظر گرفته شده است.
"""
from __future__ import annotations

import ast
import re
from functools import lru_cache

from hazm import Normalizer, WordTokenizer
from hazm import stopwords_list as _hazm_stopwords_list

# کلمات پرتکرار و کم‌اطلاع مخصوص دامنه‌ی نظرات فروشگاهی که در فهرست عمومی hazm نیستند.
# این فهرست عمداً کوتاه نگه داشته شده و باید بعد از دیدن خروجی واقعی تکمیل شود.
EXTRA_DOMAIN_STOPWORDS = {
    "محصول", "دیجی", "کالا", "دیجی‌کالا", "خرید", "خریدم", "واقعا", "واقعاً",
    "خیلی", "کلا", "کلاً", "اصلا", "اصلاً", "بازم", "دیگه", "چون", "برام",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_PUNCT_RE = re.compile(r"[^\u0600-\u06FF\u200c\s]")  # فقط حروف فارسی/عربی، نیم‌فاصله و فاصله نگه داشته می‌شود
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")  # کاراکتر تکرارشده‌ی بیش از ۲ بار (مثل "خیلیییی")

# اسم‌های مرکب پرکاربرد در نظرات فروشگاهی که وقتی با فاصله‌ی معمولی (نه نیم‌فاصله) نوشته می‌شوند،
# توکنایزر آن‌ها را به دو جزء جدا می‌شکند و یکی از اجزا (مثل «بندی») در فهرست stopword عمومی hazm
# قرار دارد و حذف می‌شود — یعنی مفهوم اصلی («بسته‌بندی» = packaging) کاملاً از دست می‌رود.
# این یافته با تست روی نمونه‌ی واقعی x.csv کشف شد. فهرست زیر عمداً کوتاه و قابل‌تکمیل است.
COMPOUND_TERM_JOINS = {
    "بسته بندی": "بسته‌بندی",
    "بسته بندیش": "بسته‌بندی",
    "بسته بندیشون": "بسته‌بندی",
}


@lru_cache(maxsize=1)
def _get_normalizer() -> Normalizer:
    return Normalizer()


@lru_cache(maxsize=1)
def _get_tokenizer() -> WordTokenizer:
    # نکته‌ی مهم عملکردی: hazm.word_tokenize() یک WordTokenizer جدید در هر فراخوانی می‌سازد
    # که ساخت آن ~۳۰۰ میلی‌ثانیه طول می‌کشد (خیلی کندتر از خود tokenize کردن!).
    # روی چند هزار نظر این یعنی ساعت‌ها زمان اجرا. اینجا فقط یک نمونه ساخته و cache می‌شود.
    return WordTokenizer()


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    return frozenset(_hazm_stopwords_list()) | frozenset(EXTRA_DOMAIN_STOPWORDS)


def normalize_text(text: str) -> str:
    """یکدست‌سازی: حذف URL، یکسان‌سازی حروف عربی/فارسی، حذف علائم غیرفارسی، فشرده‌سازی کاراکتر تکراری."""
    if not text:
        return ""
    text = _URL_RE.sub(" ", text)
    text = _get_normalizer().normalize(text)
    text = _REPEAT_CHAR_RE.sub(r"\1\1", text)
    for spaced, joined in COMPOUND_TERM_JOINS.items():
        text = text.replace(spaced, joined)
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str, min_len: int = 2, remove_stopwords: bool = True,
             extra_stopwords: set[str] | None = None) -> list[str]:
    """نرمال‌سازی + توکنایز + حذف stopword و توکن‌های خیلی کوتاه/عددی."""
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens = _get_tokenizer().tokenize(normalized)
    stopwords = _get_stopwords()
    if extra_stopwords:
        stopwords = stopwords | frozenset(extra_stopwords)

    out = []
    for tok in tokens:
        if len(tok) < min_len:
            continue
        if tok.isdigit():
            continue
        if remove_stopwords and tok in stopwords:
            continue
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# پارسر ستون‌های advantages/disadvantages
# ---------------------------------------------------------------------------
# مقادیر واقعی داده در این ستون‌ها به‌صورت رشته‌ی سریالایز‌شده‌ی لیست پایتون هستند،
# مثلاً: "['بسته بندی جالبی نداشت']" — نه یک جمله‌ی معمولی. تشخیص داده شد با اجرای
# ast.literal_eval روی نمونه‌ی واقعی x.csv که این فرض را تأیید کرد.

_BRACKET_LIST_RE = re.compile(r"^\s*\[.*\]\s*$", re.DOTALL)


def parse_bracket_list_field(value) -> tuple[str, str]:
    """یک مقدار خام ستون advantages/disadvantages را به یک رشته‌ی تمیز (join شده) تبدیل می‌کند.

    برمی‌گرداند (متن_تمیز, نوع_پردازش) که نوع_پردازش یکی از این‌هاست:
    - "missing": مقدار NaN/None/رشته‌ی خالی بود
    - "empty_list": لیست پارس شد ولی خالی بود (مثل "[]")
    - "parsed_list": با موفقیت به‌عنوان لیست پایتون پارس و اعضایش join شدند
    - "plain_string": مقدار رشته‌ی معمولی بود (فرمت لیست نداشت)، همان‌طور استفاده شد
    - "malformed_fallback": شبیه لیست بود ولی ast.literal_eval شکست خورد؛ براکت/کوتیشن با regex حذف شد
    """
    if value is None:
        return "", "missing"
    if not isinstance(value, str):
        return "", "missing"
    stripped = value.strip()
    if stripped == "" or stripped.lower() == "nan":
        return "", "missing"

    if _BRACKET_LIST_RE.match(stripped):
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, (list, tuple)):
                if not parsed:
                    return "", "empty_list"
                joined = " ".join(str(x) for x in parsed if x is not None)
                return joined, "parsed_list"
            return str(parsed), "parsed_list"
        except (ValueError, SyntaxError):
            # شبیه لیست بود ولی literal_eval شکست خورد (مثلاً کوتیشن نامتوازن) —
            # به‌جای حذف داده، براکت/کوتیشن را با regex پاک می‌کنیم و متن باقی‌مانده را نگه می‌داریم
            cleaned = re.sub(r"^\[|\]$", "", stripped)
            cleaned = re.sub(r"['\"]", "", cleaned)
            return cleaned.strip(), "malformed_fallback"

    return stripped, "plain_string"
