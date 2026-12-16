"""اعتبارسنجی و نرمال‌سازی خروجی JSON مدل.

خروجی نهایی همیشه دقیقاً یک dict با کلیدهای FIELDS (به همان ترتیب)
و مقادیر رشته‌ای است.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .prompt import FIELDS


class OutputFormatError(ValueError):
    """خروجی مدل پس از تلاش‌های ترمیم، هنوز JSON معتبر نیست."""


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def _extract_json_object(text: str) -> str:
    """اولین بلاک {...} را از متن بیرون می‌کشد (با در نظر گرفتن تو در تو)."""
    start = text.find("{")
    if start == -1:
        raise OutputFormatError("هیچ آبجکت JSON در خروجی مدل پیدا نشد.")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise OutputFormatError("آبجکت JSON در خروجی مدل ناتمام است.")


def _repair(text: str) -> str:
    """ترمیم‌های ساده برای خطاهای رایج مدل: کامای اضافه، کامنت، دوقطه‌ی هوشمند."""
    text = re.sub(r"//[^\n]*", "", text)                 # کامنت خطی
    text = re.sub(r",\s*([}\]])", r"\1", text)           # trailing comma
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", '"').replace("\u2019", '"')
    return text.strip()


def parse_card_json(raw: str) -> dict[str, str]:
    """متن خام مدل را به dict معتبر با کلیدهای دقیق تبدیل می‌کند.

    خروجی: dict با کلیدهای FIELDS به ترتیب؛ فیلدهای گم‌شده "" می‌شوند
    و کلیدهای اضافه دور ریخته می‌شوند.
    """
    body = _extract_json_object(_strip_code_fence(raw))

    data: Any = None
    for candidate in (body, _repair(body)):
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue

    if not isinstance(data, dict):
        raise OutputFormatError("خروجی مدل یک JSON object نیست.")

    normalized: dict[str, str] = {}
    for field in FIELDS:
        value = data.get(field, "")
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        normalized[field] = "" if value is None else str(value).strip()
    return normalized


def dumps_card(card: dict[str, str]) -> str:
    """JSON نهایی با همان کلیدها و ترتیب، فارسی خوانا (بدون escape)."""
    return json.dumps(card, ensure_ascii=False, indent=2)