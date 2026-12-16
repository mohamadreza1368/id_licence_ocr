"""تست لایه‌های امنیتی: هدرها، traversal، API key، سقف آپلود، lockout لاگین."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="nid_sec_"))
os.environ["DATA_DIR"] = str(_tmp)
os.environ["DATABASE_PATH"] = str(_tmp / "sec.db")
os.environ["API_KEY"] = "test-secret-key"
os.environ["MAX_RETRIES"] = "0"
os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:9/v1"  # رد اتصال سریع
os.environ["VLLM_MODEL"] = "mock"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from src import settings  # noqa: E402
from src.api import app  # noqa: E402

OUTPUTS_DIR = settings.OUTPUTS_DIR

KEY = {"X-API-Key": "test-secret-key"}
c = TestClient(app)

# ۱) هدرهای امنیتی
r = c.get("/health")
for h in ("x-content-type-options", "x-frame-options", "referrer-policy", "content-security-policy"):
    assert h in r.headers, f"missing header {h}"
assert r.headers["x-frame-options"] == "DENY"
assert "default-src 'self'" in r.headers["content-security-policy"]
assert r.json() == {"status": "ok"}, "health leaked internals"
print("1. security headers + minimal health: OK")

# ۲) path traversal در /outputs/{name}
# (توجه: ".../.." توسط خود HTTP client نرمال می‌شود و به endpoint لیست می‌رسد؛
#  traversal واقعی با %2f داخل یک سگمنت امتحان می‌شود)
for bad in ("..%2F..%2F.env", "%2e%2e%2f%2e%2e%2fapp.db", "..\\..\\.env", "%2e%2e%2fgood.json", "%2e%2e%2f%2e%2e%2f%2e%2e%2f.env"):
    r = c.get(f"/outputs/{bad}", headers=KEY)
    assert r.status_code in (400, 404), f"traversal {bad} -> {r.status_code}"
print("2. path traversal blocked (400/404): OK")

# خواندن مجاز یک خروجی واقعی
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUTS_DIR / "good.json").write_text(json.dumps({"نام": "تست"}), encoding="utf-8")
r = c.get("/outputs/good.json", headers=KEY)
assert r.status_code == 200 and r.json()["نام"] == "تست", r.text
print("3. legitimate output readable with key: OK")

# ۴) API key روی مسیرهای محافظت‌شده
r = c.get("/outputs/good.json")
assert r.status_code == 401, r.status_code
r = c.post("/extract/base64", json={"image_base64": "!!!!"})
assert r.status_code == 401, r.status_code
r = c.post("/extract/base64", json={"image_base64": "aGVsbG8="}, headers=KEY)
assert r.status_code in (400, 502), r.status_code  # auth رد شد ولی پردازش ادامه یافت
print("4. API key enforced (401 without, passes with): OK")

# ۵) سقف حجم آپلود
big = b"\xff\xd8\xff" + b"0" * (settings.MAX_UPLOAD_IMAGE_MB * 1024 * 1024 + 1024)
r = c.post(
    "/extract",
    files={"file": ("big.jpg", big, "image/jpeg")},
    headers=KEY,
)
assert r.status_code == 413, r.status_code
print("5. upload size cap (413): OK")

# ۶) lockout لاگین
from src import dashboard  # noqa: E402

dashboard._failures.clear()
for i in range(settings.LOGIN_MAX_FAILURES):
    r = c.post("/dashboard/login", data={"username": "admin", "password": "wrong"})
    assert r.status_code == 401, (i, r.status_code)
r = c.post("/dashboard/login", data={"username": "admin", "password": "wrong"})
assert r.status_code == 429 and "Retry-After" in r.headers, r.status_code
print("6. login brute-force lockout (429): OK")

# ۷) رگرسیون: لاگین موفق و آمار
dashboard._failures.clear()
r = c.post(
    "/dashboard/login",
    data={"username": settings.DASHBOARD_USERNAME, "password": settings.DASHBOARD_PASSWORD},
    follow_redirects=False,
)
assert r.status_code == 303, r.status_code
cookie = r.headers.get("set-cookie", "")
assert "httponly" in cookie.lower() and "samesite=lax" in cookie.lower(), cookie
r = c.get("/dashboard/api/stats")
assert r.status_code == 200
print("7. regression login + stats: OK")

print("ALL SECURITY TESTS OK")