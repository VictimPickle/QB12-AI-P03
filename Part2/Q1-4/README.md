# دستیار هوشمند خرید و تحلیل محصولات دیجی‌کالا

اسکلت کد برای «پروژه سوم» بوت‌کمپ هوش مصنوعی کوئرا.

> این README تمرکزش روی **بخش ۴ (تحلیل مدیریتی)** است که در این مرحله بازسازی و در برابر
> نمونه‌ی واقعی داده تست شده. بخش‌های ۱ تا ۳ (جست‌وجو، QA، مقایسه) و پیش‌بینی
> `recommendation_status` در فایل‌های `src/search_agent.py`, `src/qa_agent.py`,
> `src/compare_agent.py`, `src/recommendation_model.py` هستند و مستقل از بخش ۴ کار می‌کنند.

## نصب

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

متغیرهای محیطی لازم فقط برای تفسیر LLM (اختیاری) در `.env`:
```
OPENAI_API_KEY=...
LLM_MODEL=gpt-4o-mini
BUDGET_USD=5.0
```

## بخش ۴: تحلیل مدیریتی — وضعیت داده

**نکته‌ی مهم درباره‌ی داده‌ی موجود:** در این مرحله فقط یک نمونه‌ی واقعی بسیار کوچک در دسترس بود
(`y.csv` = ۵ محصول، `x.csv` = ۵ نظر)، نه دیتاست کامل (که در huggingface است و در sandbox فعلی
دسترسی شبکه‌اش مسدود است). بنابراین دو نوع اجرا در `reports/` وجود دارد که باید همیشه از هم
تفکیک شوند:

| پوشه | منبع داده | هدف |
|---|---|---|
| `reports/real_sample/` | نمونه‌ی واقعی ۵×۵ (`x.csv`/`y.csv`) | اعتبارسنجی اسکیما و مکانیزم پردازش روی داده‌ی واقعی |
| `reports/synthetic_demo/` | داده‌ی synthetic (۴۰۰ محصول، ~۷۱۴۶ نظر، `analysis/synthetic_data.py`) | نمایش روش‌شناسی آماری در مقیاس واقعی |

**یافته‌ی کلیدی از نمونه‌ی واقعی:** ۰ از ۵ نظر (`comments.product_id`) به هیچ‌کدام از ۵ محصول
(`products.id`) در همین نمونه اشاره نمی‌کنند (۰٪ تطابق ارجاعی). این طبیعی است چون `x.csv` و
`y.csv` دو نمونه‌ی *مستقل* از دو جدول‌اند، نه یک subset مشترک join‌شده — و **نباید به‌عنوان
کیفیت داده‌ی کل دیتاست واقعی تفسیر شود.** به همین دلیل تحلیل‌های ۱ تا ۳ روی این نمونه خروجی خالی
می‌دهند (که رفتار درست و بدون کرش سیستم است، نه باگ) — نتایج آماری معنادار فقط از اجرای synthetic
قابل ارائه است تا زمانی که دیتاست کامل در دسترس باشد.

## یافته‌های اعتبارسنجی اسکیمای واقعی (`reports/real_sample/schema_validation.json`)

بررسی مستقیم `x.csv`/`y.csv` چند فرض اولیه را رد یا اصلاح کرد:

1. **`advantages`/`disadvantages` رشته‌ی سریالایز‌شده‌ی لیست پایتون‌اند**، نه جمله‌ی معمولی —
   مثلاً `"['بسته بندی جالبی نداشت']"`. با `ast.literal_eval` (+ fallback امن) در
   `analysis/text_normalize.parse_bracket_list_field` پردازش می‌شوند.
2. **`created_at` تاریخ شمسی/جلالی فارسی است** (مثل «۲۳ شهریور ۱۴۰۲»)، نه میلادی. نسخه‌ی قبلی
   کد با `pd.to_datetime` همه‌ی مقادیر را بی‌سروصدا به `NaT` تبدیل می‌کرد — این باگ با همین نمونه
   کشف و رفع شد؛ حالا رشته‌ی خام بدون تبدیل نگه داشته می‌شود (`created_at_raw`).
3. **`products.Rate` مقیاسی متفاوت و بزرگ‌تر از `comments.rate` دارد** (نمونه: ۷۸ تا ۹۰ در برابر
   ۰ تا ۳)، احتمالاً درصدی/۰-۱۰۰ است نه ستاره‌ی ۵تایی. این دو مفهوم **در هیچ‌جای کد با هم قاطی
   نمی‌شوند** — نرخ پیشنهاد همیشه فقط از `recommendation_status` محاسبه می‌شود.
4. **`Is_Fake`** در نمونه واقعاً `bool` است (نه رشته یا ۰/۱).
5. **`Category2` و `true_to_size_rate`** در نمونه ۱۰۰٪ missing بودند.
6. کشف جانبی در تست: `hazm` کلمه‌ی «بندی» را stopword می‌داند، پس «بسته بندی» (وقتی با فاصله‌ی
   معمولی نه نیم‌فاصله نوشته شود) به «بسته» + یک stopword حذف‌شده می‌شکند و مفهوم «بسته‌بندی»
   (packaging) از دست می‌رود. یک نگاشت کوچک و مستند (`COMPOUND_TERM_JOINS`) این را قبل از
   توکنایز اصلاح می‌کند.

## روش‌شناسی سه تحلیل اصلی (`analysis/manager_analytics.py`)

### ۱. حجم نظر بالا + نرخ پیشنهاد پایین
آستانه‌ی «حجم بالا» به‌صورت پیش‌فرض از **صدک ۷۵ام توزیع تعداد نظر به ازای محصول** در همان
زیرمجموعه (نه عدد ثابت دلخواه) گرفته می‌شود؛ در اجرای synthetic این صدک برابر ۱۸ نظر بود. رتبه‌بندی
بر اساس **کران پایین Wilson score interval** (۹۵٪ اطمینان) انجام می‌شود، نه نرخ خام — چون نرخ خام
برای نمونه‌ی کوچک (مثلاً ۲ نظر، ۱۰۰٪ پیشنهاد) گمراه‌کننده است. آستانه با `--min-reviews` قابل
override است.

### ۲. مقایسه‌ی برندها
آمار سطح-نظر (`n_reviews`, `n_recommended`, ...) و سطح-محصول (`n_products`) **جدا** گزارش
می‌شوند تا برند با ۱ محصول و ۲۰هزار نظر با برند ۵۰۰-محصولی هم‌حجم قاطی نشود. هر برند با کران
پایین/بالای Wilson و پرچم `reliable_sample` (بر اساس `--min-reviews-per-brand`, پیش‌فرض میانه‌ی
تعداد نظر برندها) مشخص می‌شود.

### ۳. کلمات کلیدی منفی
پایپ‌لاین: `parse_bracket_list_field` → نرمال‌سازی hazm (+ اصلاح ترکیب «بسته‌بندی») → توکنایز →
حذف stopword (فهرست ۳۸۹تایی hazm + فهرست دامنه‌ای کوچک) → **فیلتر Document Frequency خودکار**
(جدید): کلماتی که در بیش از `--max-document-frequency` (پیش‌فرض ۸۰٪) نظرات ظاهر می‌شوند، حذف
می‌شوند چون دیگر تمایزدهنده نیستند؛ فقط وقتی حداقل ۵۰ نظر متن‌دار وجود داشته باشد فعال می‌شود
(`--max-document-frequency 1.0` غیرفعالش می‌کند). دو معیار فراوانی جدا گزارش می‌شود:
`raw_frequency` (کل تکرار) و `review_frequency` (تعداد نظرات متمایز) تا یک نظر پرتکرار نتیجه را
منحرف نکند.

**محدودیت‌های شناخته‌شده:** بدون stemming/lemmatization؛ فهرست stopword عمومی است نه
دامنه‌ای کامل؛ `COMPOUND_TERM_JOINS` فقط چند ترکیب پرکاربرد را پوشش می‌دهد.

## اجرا

```bash
# ۱) پاک‌سازی داده
python -m src.data_prep --products PATH/TO/y.csv --comments PATH/TO/x.csv --out-dir data/processed

# ۲) بخش ۴ کامل
python -m src.analytics_agent --run-all --data-dir data/processed --out-dir reports/run1

# یا تک‌تک:
python -m src.analytics_agent --eda --data-dir data/processed --out-dir reports/run1
python -m src.analytics_agent --low-recommendation --category1 "کیف و کفش"
python -m src.analytics_agent --brand-analysis --with-interpretation   # هزینه‌ی API دارد
python -m src.analytics_agent --negative-keywords --max-document-frequency 0.8

# ۳) ارزیابی مستقل بخش ۴
python -m eval.analytics_eval --data-dir data/processed --out-dir reports/run1
python -m eval.analytics_eval --smoke-test   # با داده‌ی synthetic، بدون نیاز به CSV واقعی
```

## نتایج ارزیابی (`eval/analytics_eval.py`) روی داده‌ی synthetic

۵ از ۶ تست پاس شدند. `ranking_stability` (میانگین همبستگی اسپیرمن ۰.۳۷ زیر bootstrap resampling)
عمداً fail علامت خورده — این یک یافته‌ی واقعی است (با ~۱۵ نظر/محصول در synthetic، رتبه‌بندی
واقعاً به نمونه‌گیری مجدد حساس است)، نه باگ کد.

## ساختار پوشه‌ها (فقط بخش ۴)

```
analysis/
  text_normalize.py      نرمال‌سازی/توکنایز فارسی + پارسر advantages/disadvantages
  eda.py                  schema_validation() + run_full_eda() (آستانه‌های داده‌محور)
  manager_analytics.py    ۳ تحلیل اصلی، Wilson score، فیلتر DF — بدون هیچ LLM
  synthetic_data.py       فقط تست/دمو، جزو pipeline تولید نیست
src/
  data_prep.py             پاک‌سازی با گزارش مرحله‌به‌مرحله (cleaning_report.json)
  analytics_agent.py        CLI بخش ۴ (فقط ارکستراسیون + تفسیر اختیاری LLM)
eval/
  analytics_eval.py         ارزیابی مستقل بخش ۴ (۷ نوع تست)
reports/
  real_sample/               خروجی روی نمونه‌ی واقعی ۵×۵
  synthetic_demo/            خروجی روی داده‌ی synthetic
  METHODOLOGY_REPORT.md      گزارش تلفیقی نهایی
```
