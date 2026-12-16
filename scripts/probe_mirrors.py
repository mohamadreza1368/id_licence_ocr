"""کوتاه‌ترین کاوش آینه‌های IME برای pip و docker (موقت)."""
import json
import urllib.error
import urllib.request

BASE = "https://repo.ime.co.ir"


def get(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "probe/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


# ۱) فهرست ریپازیتوری‌های Nexus
try:
    status, body = get(f"{BASE}/service/rest/v1/repositories")
    repos = json.loads(body)
    print("NEXUS REPOSITORIES:")
    for repo in repos:
        print(f"  {repo.get('format', '?'):10} {repo.get('type', '?'):8} {repo.get('name')}")
except urllib.error.HTTPError as e:
    print("repositories API:", e.code)
except Exception as e:
    print("repositories API failed:", type(e).__name__, str(e)[:100])

# ۲) حدس نام‌های رایج pypi
for name in ("pypi", "pypi-group", "pypi-proxy", "pypi-all", "pypi-remote", "pypi-virtual"):
    url = f"{BASE}/repository/{name}/simple/fastapi/"
    try:
        status, body = get(url, timeout=10)
        print(f"OK {status}  {url}")
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}  {url}")
    except Exception as e:
        print(f"NO {type(e).__name__}  {url}")