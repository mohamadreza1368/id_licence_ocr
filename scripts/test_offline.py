"""تست آفلاین بودن کامل داشبورد.

هیچ ارجاع خارجی (CDN/font/.script/style) در صفحات رندر‌شده وجود نداشته باشد،
همه‌ی assetهای محلی واقعاً سرو شوند، و CSP فقط 'self' را مجاز بداند.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from src import settings  # noqa: E402
from src.api import app  # noqa: E402

# الگوهای ارجاع خارجی واقعی (نه xmlns، نه data:)
EXTERNAL_PATTERNS = [
    re.compile(r"""(?:href|src)\s*=\s*["'](?:https?:)?//""", re.I),
    re.compile(r"""url\(\s*["']?(?:https?:)?//""", re.I),
    re.compile(r"@import", re.I),
    re.compile(r"fonts\.(googleapis|gstatic)\.com", re.I),
    re.compile(r"(cdn|unpkg|jsdelivr|bootcss|cdnjs)[.\w-]*\.(com|net|ir|io)", re.I),
]

XMLNS = re.compile(r"xmlns\s*=\s*['\"][^'\"]+['\"]")


def assert_offline(html: str, label: str) -> None:
    cleaned = XMLNS.sub("xmlns=removed", html)
    for pat in EXTERNAL_PATTERNS:
        m = pat.search(cleaned)
        assert not m, f"{label}: ارجاع خارجی یافت شد: {m.group(0)!r}"
    assert "__FAVICON__" not in html and "__CSS__" not in html and "__LOGO__" not in html
    print(f"  {label}: بدون ارجاع خارجی ✓")


c = TestClient(app)

# صفحه‌ی لاگین
r = c.get("/dashboard")
assert r.status_code == 200
assert_offline(r.text, "login page")
assert "data:image/svg+xml" in r.text, "favicon data URI missing"

# صفحه‌ی داشبورد (لاگین رفته)
r = c.post(
    "/dashboard/login",
    data={"username": settings.DASHBOARD_USERNAME, "password": settings.DASHBOARD_PASSWORD},
    follow_redirects=False,
)
assert r.status_code == 303
r = c.get("/dashboard")
assert r.status_code == 200
assert_offline(r.text, "dashboard page")

# CSP فقط 'self'
csp = r.headers.get("content-security-policy", "")
assert "'self'" in csp and "http://" not in csp.replace("http://www.w3.org", "") and "https://" not in csp, csp
print("  CSP: فقط 'self' ✓")

# همه‌ی assetهای محلی CSS واقعاً سرو شوند
assets = set(re.findall(r"url\('(/static/[^']+)'\)", r.text))
assert assets, "no local static assets referenced"
for asset in sorted(assets):
    ar = c.get(asset)
    assert ar.status_code == 200, f"{asset} -> {ar.status_code}"
    print(f"  local asset {asset}: 200 ✓")

# fetch/endpointهای JS نسبی باشند (همه‌چیز روی خودسرور)
js_src = r.text[r.text.find("<script>"):]
assert "fetch('/dashboard/api/stats')" in js_src, "JS fetch not relative"
assert not re.search(r"fetch\(\s*['\"](?:https?:)?//", js_src), "JS fetches external URL"
print("  JS fetchها نسبی ✓")

print("ALL OFFLINE TESTS OK")