"""بازرسی سریع دیتابیس پردازش‌ها.

استفاده:
    python scripts/inspect_db.py            # خلاصه + ۲۰ رکورد آخر
    python scripts/inspect_db.py 0073351271 # جست‌وجو با شماره ملی
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import db  # noqa: E402


def main() -> int:
    if len(sys.argv) > 1:
        nid = sys.argv[1]
        rows = db.search_by_national_id(nid)
        print(f"نتایج برای شماره ملی {nid}: {len(rows)}")
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0

    summary = db.summary(limit=20)
    print("=== خلاصه ===")
    for key in ("total", "success", "failed", "today", "avg_ms", "min_ms", "max_ms", "last_run"):
        print(f"  {key}: {summary[key]}")
    print("\n=== ۲۰ رکورد اخیر ===")
    for rec in summary["recent"]:
        card = rec.get("card") or {}
        card_brief = "، ".join(f"{k}={v}" for k, v in card.items() if v) or "—"
        print(f"  [{rec['status']:^7}] {rec['ts']}  {rec['image']}  {rec['elapsed_ms']}ms")
        if card_brief != "—":
            print(f"           کارت: {card_brief}")
    print(f"\nدیتابیس: {db.DB_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())