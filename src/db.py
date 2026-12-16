"""لایه‌ی ذخیره‌سازی پایدار با SQLite.

همه‌ی رویدادهای پردازش + فیلدهای استخراج‌شده‌ی کارت در یک جدول ذخیره
می‌شوند. SQLite با کتابخانه‌ی استاندارد پایتون کار می‌کند (بدون وابستگی
جدید) و برای این حجم داده کاملاً مناسب است.

مسیر پیش‌فرض: data/app.db  (قابل تغییر با متغیر محیطی DATABASE_PATH)

اتصال به‌ازای هر عملیات باز/بسته می‌شود (ایمن در برابر چندریشتی FastAPI)
و حالت WAL برای خواندن/نوشتن همزمان فعال است.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import settings

logger = logging.getLogger(__name__)

DB_PATH = Path(os.getenv("DATABASE_PATH", settings.DATA_DIR / "app.db"))
JSONL_LEGACY = settings.DATA_DIR / "stats" / "records.jsonl"

_schema_ready = False
_init_lock = threading.Lock()

# نگاشت فیلدهای فارسی خروجی مدل به نام ستون انگلیسی
_CARD_COLUMNS = {
    "نام": "name",
    "نام خانوادگی": "family_name",
    "نام پدر": "father_name",
    "شماره ملی": "national_id",
    "تاریخ تولد": "birth_date",
    "پایان اعتبار": "expiry_date",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS processing_records (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT    NOT NULL,             -- زمان محلی (ISO)
    image_name  TEXT    NOT NULL,             -- نام فایل تصویر
    image_path  TEXT,                         -- مسیر کامل تصویر
    output_path TEXT,                         -- مسیر JSON خروجی (در صورت موفقیت)
    status      TEXT    NOT NULL,             -- success | failed
    elapsed_ms  REAL,                         -- زمان پری‌دیکشن (میلی‌ثانیه)
    error       TEXT,                         -- پیام خطا (در صورت شکست)
    model       TEXT,                         -- نام مدل استفاده‌شده
    name        TEXT,
    family_name TEXT,
    father_name TEXT,
    national_id TEXT,
    birth_date  TEXT,
    expiry_date TEXT
);
CREATE INDEX IF NOT EXISTS idx_records_ts     ON processing_records(ts);
CREATE INDEX IF NOT EXISTS idx_records_status ON processing_records(status);
CREATE INDEX IF NOT EXISTS idx_records_nid    ON processing_records(national_id);
"""


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_jsonl() -> None:
    """یک‌بار رکوردهای قدیمی records.jsonl را به دیتابیس منتقل می‌کند."""
    if not JSONL_LEGACY.exists():
        return
    with _conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM processing_records").fetchone()[0]
        if count > 0:
            return  # قبلاً منتقل شده
        rows = []
        for line in JSONL_LEGACY.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append(
                (
                    entry.get("ts"),
                    entry.get("image"),
                    None,
                    None,
                    entry.get("status", "failed"),
                    entry.get("elapsed_ms"),
                    entry.get("error"),
                    None,
                )
            )
        if rows:
            conn.executemany(
                """INSERT INTO processing_records
                   (ts, image_name, image_path, output_path, status, elapsed_ms, error, model)
                   VALUES (?,?,?,?,?,?,?,?)""",
                rows,
            )
            logger.info("migration: %d رکورد قدیمی از JSONL به دیتابیس منتقل شد.", len(rows))


def init_db() -> None:
    """ساخت جداول (اگر وجود نداشته باشند) و اجرای مهاجرت یک‌باره."""
    global _schema_ready
    if _schema_ready:
        return
    with _init_lock:
        if _schema_ready:
            return
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _conn() as conn:
            conn.executescript(_SCHEMA)
        _migrate_jsonl()
        _schema_ready = True


def record_processing(
    image: str | Path,
    status: str,
    elapsed_ms: float,
    error: str | None = None,
    card: dict | None = None,
    output_path: str | Path | None = None,
    model: str | None = None,
) -> None:
    """ثبت یک رویداد پردازش همراه با فیلدهای کارت (در صورت موفقیت)."""
    init_db()
    image = Path(image)
    card = card or {}
    with _conn() as conn:
        conn.execute(
            """INSERT INTO processing_records
               (ts, image_name, image_path, output_path, status, elapsed_ms, error, model,
                name, family_name, father_name, national_id, birth_date, expiry_date)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now().isoformat(timespec="seconds"),
                image.name,
                str(image),
                str(output_path) if output_path else None,
                status,
                round(elapsed_ms, 1),
                (str(error)[:500] if error else None),
                model or settings.VLLM_MODEL,
                card.get("نام"),
                card.get("نام خانوادگی"),
                card.get("نام پدر"),
                card.get("شماره ملی"),
                card.get("تاریخ تولد"),
                card.get("پایان اعتبار"),
            ),
        )


def _row_to_dict(row: sqlite3.Row) -> dict:
    """تبدیل ردیف به dict سازگار با داشبورد + فیلدهای کارت."""
    data = dict(row)
    return {
        "ts": data.get("ts"),
        "image": data.get("image_name"),
        "image_path": data.get("image_path"),
        "output_path": data.get("output_path"),
        "status": data.get("status"),
        "elapsed_ms": data.get("elapsed_ms"),
        "error": data.get("error"),
        "model": data.get("model"),
        "card": {
            "نام": data.get("name"),
            "نام خانوادگی": data.get("family_name"),
            "نام پدر": data.get("father_name"),
            "شماره ملی": data.get("national_id"),
            "تاریخ تولد": data.get("birth_date"),
            "پایان اعتبار": data.get("expiry_date"),
        },
    }


def summary(limit: int = 100) -> dict:
    """خلاصه‌ی کل + رویدادهای اخیر؛ همان ساختار پاسخ قبلی داشبورد."""
    init_db()
    with _conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM processing_records").fetchone()[0]
        success = conn.execute(
            "SELECT COUNT(*) FROM processing_records WHERE status='success'"
        ).fetchone()[0]
        today = datetime.now().date().isoformat()
        today_count = conn.execute(
            "SELECT COUNT(*) FROM processing_records WHERE date(ts)=date(?)", (today,)
        ).fetchone()[0]
        stats_row = conn.execute(
            """SELECT AVG(elapsed_ms) AS avg, MIN(elapsed_ms) AS min, MAX(elapsed_ms) AS max
               FROM processing_records WHERE status='success' AND elapsed_ms IS NOT NULL"""
        ).fetchone()
        last_run = conn.execute(
            "SELECT ts FROM processing_records ORDER BY id DESC LIMIT 1"
        ).fetchone()
        recent_rows = conn.execute(
            "SELECT * FROM processing_records ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    recent = [_row_to_dict(r) for r in recent_rows]
    return {
        "total": total,
        "success": success,
        "failed": total - success,
        "today": today_count,
        "avg_ms": round(stats_row["avg"], 1) if stats_row and stats_row["avg"] is not None else None,
        "min_ms": round(stats_row["min"], 1) if stats_row and stats_row["min"] is not None else None,
        "max_ms": round(stats_row["max"], 1) if stats_row and stats_row["max"] is not None else None,
        "last_run": last_run["ts"] if last_run else None,
        "recent": recent,
    }


def search_by_national_id(national_id: str, limit: int = 50) -> list[dict]:
    """جست‌وجوی پردازش‌ها بر اساس شماره ملی (کمکی برای کوئری)."""
    init_db()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM processing_records WHERE national_id=? ORDER BY id DESC LIMIT ?",
            (national_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]