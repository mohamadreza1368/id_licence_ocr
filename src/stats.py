"""لایه‌ی آمار — نمای سازگار روی لایه‌ی دیتابیس.

توابع record() و summary() همان امضاهای قبلی را نگه داشته‌اند تا
pipeline.py و dashboard.py بدون تغییر بمانند؛ ذخیره‌سازی واقعی اکنون
در db.py (SQLite) انجام می‌شود.
"""
from __future__ import annotations

import logging
from pathlib import Path

from . import db

logger = logging.getLogger(__name__)


def record(
    image: str | Path,
    status: str,
    elapsed_ms: float,
    error: str | None = None,
    card: dict | None = None,
    output_path: str | Path | None = None,
) -> None:
    """ثبت یک رویداد پردازش در دیتابیس.

    خطا در ذخیره‌ی آمار نباید پردازش اصلی را بشکند.
    """
    try:
        db.record_processing(
            image, status, elapsed_ms, error=error, card=card, output_path=output_path
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("ذخیره‌ی آمار در دیتابیس ناموفق بود: %s", exc)


def summary(limit: int = 100) -> dict:
    """خلاصه‌ی کل + رویدادهای اخیر (برای داشبورد)."""
    return db.summary(limit)