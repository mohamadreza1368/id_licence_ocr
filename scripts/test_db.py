"""تست لایه‌ی دیتابیس: ثبت موفق/ناموفق، خلاصه، جست‌وجو و مهاجرت JSONL."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# دیتابیس موقت تا تست، دیتابیس واقعی را آلوده نکند
_tmp = Path(tempfile.mkdtemp(prefix="nid_db_test_"))
import os

os.environ["DATABASE_PATH"] = str(_tmp / "test.db")
os.environ.setdefault("DATA_DIR", str(_tmp))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import db  # noqa: E402


def main() -> int:
    db.init_db()
    assert db.DB_PATH.exists(), "db file not created"

    # موفق با کارت
    db.record_processing(
        "card_a.jpg", "success", 1234.5,
        card={"نام": "علی", "نام خانوادگی": "رضایی", "نام پدر": "محمد",
              "شماره ملی": "0073351271", "تاریخ تولد": "1362-07-15",
              "پایان اعتبار": "1402-07-15"},
        output_path="data/outputs/card_a.json",
    )
    # ناموفق
    db.record_processing("card_b.jpg", "failed", 900.0, error="timeout")

    s = db.summary()
    assert s["total"] == 2, s
    assert s["success"] == 1 and s["failed"] == 1, s
    assert s["avg_ms"] == 1234.5, s
    assert s["today"] == 2, s
    assert s["last_run"] is not None

    recent = s["recent"]
    assert recent[0]["image"] == "card_b.jpg"  # جدیدترین اول
    assert recent[1]["card"]["نام"] == "علی"
    assert recent[1]["card"]["شماره ملی"] == "0073351271"
    assert recent[0]["error"] == "timeout"

    hits = db.search_by_national_id("0073351271")
    assert len(hits) == 1 and hits[0]["image"] == "card_a.jpg", hits

    # مهاجرت JSONL: یک فایل قدیمی بساز و init مجدد را تست کن
    legacy = _tmp / "stats" / "records.jsonl"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(
        json.dumps({"ts": "2026-01-01T00:00:00", "image": "old.jpg", "status": "success",
                    "elapsed_ms": 500.0}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    db.JSONL_LEGACY = legacy
    db._schema_ready = False  # وادار به اجرای مجدد مهاجرت
    # جدول الان خالی نیست، پس مهاجرت باید رد شود (بدون خطا)
    db.init_db()
    s2 = db.summary()
    assert s2["total"] == 2, s2  # رکورد قدیمی اضافه نشده چون جدول خالی نبوده

    print("ALL DB TESTS OK")
    print(f"db: {db.DB_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())