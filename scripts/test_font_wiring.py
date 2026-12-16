"""تست یک‌باره‌ی اتصال فونت وزیرمتن به داشبورد."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from src import settings  # noqa: E402
from src.api import app  # noqa: E402

c = TestClient(app)

r = c.get("/dashboard")
assert r.status_code == 200
html = r.text
assert "@font-face" in html, "font-face missing"
assert "Vazirmatn-Regular.woff2" in html, "regular face missing"
assert "Vazirmatn-Medium.woff2" in html, "medium face missing"
assert "Vazirmatn-SemiBold.woff2" in html, "semibold face missing"
assert "'Vazirmatn',Vazirmatn,Tahoma" in html, "font stack missing"
assert "__CSS__" not in html and "__LOGO__" not in html
print("dashboard: font-face wired, no placeholders")

r = c.post(
    "/dashboard/login",
    data={"username": settings.DASHBOARD_USERNAME, "password": settings.DASHBOARD_PASSWORD},
    follow_redirects=False,
)
assert r.status_code == 303

r = c.get("/static/fonts/README.md")
assert r.status_code == 200, f"static mount broken: {r.status_code}"
print("static mount: 200")

r = c.get("/static/fonts/Vazirmatn-Regular.woff2")
print(f"font file (404 expected until downloaded): {r.status_code}")

r = c.get("/dashboard/api/stats")
assert r.status_code == 200
print("ALL FONT TESTS OK")