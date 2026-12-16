"""تست end-to-end: خط لوله -> دیتابیس -> API داشبورد (با سرور ماک).

دیتابیس موقت استفاده می‌شود تا app.db واقعی آلوده نشود.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="nid_e2e_"))
os.environ["DATA_DIR"] = str(_tmp)          # ایزوله‌سازی کامل (تصاویر/خروجی/JSONL)
os.environ["DATABASE_PATH"] = str(_tmp / "e2e.db")
os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:8124/v1"
os.environ.setdefault("VLLM_MODEL", "mock-vision")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from src import db, settings  # noqa: E402
from src.api import app  # noqa: E402
from src.pipeline import process_image  # noqa: E402

IMAGE = Path(r"D:\my projects\test\id-card-rotated.jpg")


def main() -> int:
    assert IMAGE.exists(), f"test image missing: {IMAGE}"

    result = process_image(IMAGE)
    card = result["card"]
    assert card["نام"] == "علی", card

    # دیتابیس باید یک رکورد موفق با فیلدهای کارت داشته باشد
    s = db.summary()
    assert s["total"] == 1, s
    assert s["success"] == 1 and s["failed"] == 0, s
    rec = s["recent"][0]
    assert rec["status"] == "success"
    assert rec["card"]["شماره ملی"] == "0073351271", rec["card"]
    assert rec["output_path"], "output_path not stored"

    # API داشبورد باید همان داده را از دیتابیس برگرداند
    c = TestClient(app)
    r = c.post(
        "/dashboard/login",
        data={"username": settings.DASHBOARD_USERNAME, "password": settings.DASHBOARD_PASSWORD},
        follow_redirects=False,
    )
    assert r.status_code == 303
    r = c.get("/dashboard/api/stats")
    assert r.status_code == 200
    api = r.json()
    assert api["total"] == 1 and api["success"] == 1, api
    assert api["recent"][0]["card"]["نام"] == "علی", api["recent"][0]

    print(f"processed  -> {result['image']}")
    print(f"db record  -> id stored, national_id={rec['card']['شماره ملی']}")
    print(f"db file    -> {db.DB_PATH}")
    print(f"api stats  -> total={api['total']} success={api['success']}")
    print("E2E DB TEST OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())