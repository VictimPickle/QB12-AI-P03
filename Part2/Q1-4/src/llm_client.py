"""
Wrapper نازک روی API مدل زبانی که:
- هر تماس را با تعداد توکن ورودی/خروجی و هزینه‌ی تخمینی در reports/api_usage.csv لاگ می‌کند
- امکان محدود کردن سقف هزینه (بودجه‌ی ۵ دلاری پروژه) را می‌دهد

از یک API سازگار با OpenAI استفاده می‌شود؛ در صورت استفاده از سرویس دیگر فقط
تابع `_call_raw` را عوض کنید.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

USAGE_LOG = Path("reports/api_usage.csv")
USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)

# قیمت هر ۱ میلیون توکن؛ قبل از اجرای واقعی با قیمت روز مدل انتخابی‌تان به‌روزرسانی کنید
PRICE_PER_M_INPUT = float(os.getenv("PRICE_PER_M_INPUT", "0.15"))
PRICE_PER_M_OUTPUT = float(os.getenv("PRICE_PER_M_OUTPUT", "0.60"))
BUDGET_USD = float(os.getenv("BUDGET_USD", "5.0"))


class BudgetExceededError(RuntimeError):
    pass


def _read_total_spent() -> float:
    if not USAGE_LOG.exists():
        return 0.0
    total = 0.0
    with open(USAGE_LOG, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += float(row["cost_usd"])
    return total


def _log_usage(purpose: str, model: str, in_tok: int, out_tok: int, cost: float):
    new_file = not USAGE_LOG.exists()
    with open(USAGE_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "purpose", "model", "input_tokens", "output_tokens", "cost_usd"])
        w.writerow([int(time.time()), purpose, model, in_tok, out_tok, f"{cost:.6f}"])


def _call_raw(model: str, system: str, user: str, max_tokens: int = 800, retries: int = 3) -> tuple[str, int, int]:
    from openai import OpenAI, APIConnectionError, RateLimitError, APITimeoutError

    client = OpenAI()
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage
            return text, usage.prompt_tokens, usage.completion_tokens
        except (APIConnectionError, RateLimitError, APITimeoutError) as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM API بعد از {retries} تلاش موفق نبود: {last_exc}") from last_exc


def call_llm(system: str, user: str, purpose: str, model: str | None = None, max_tokens: int = 800) -> str:
    model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")

    spent = _read_total_spent()
    if spent >= BUDGET_USD:
        raise BudgetExceededError(f"بودجه‌ی {BUDGET_USD}$ مصرف شده است (تاکنون {spent:.4f}$).")

    text, in_tok, out_tok = _call_raw(model, system, user, max_tokens=max_tokens)
    cost = (in_tok / 1_000_000) * PRICE_PER_M_INPUT + (out_tok / 1_000_000) * PRICE_PER_M_OUTPUT
    _log_usage(purpose, model, in_tok, out_tok, cost)
    return text
