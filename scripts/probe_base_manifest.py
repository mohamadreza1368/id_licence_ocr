"""تست manifest ایمیج پایه از مسیرهای proxy میرور Nexus."""
import time
import urllib.request

URLS = [
    "https://repo.ime.co.ir/repository/docker.jamko.ir-proxy/v2/library/python/manifests/3.12-slim",
    "https://repo.ime.co.ir/repository/docker.mobinhost.com-proxy/v2/library/python/manifests/3.12-slim",
]
ACCEPT = ", ".join(
    [
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.index.v1+json",
    ]
)

for url in URLS:
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"Accept": ACCEPT, "User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            body = r.read()
            ctype = r.headers.get("content-type")
            print(f"OK {r.status} in {time.time() - t0:.1f}s  {len(body)} bytes  ctype={ctype}")
    except Exception as e:
        print(f"NO {type(e).__name__} {str(e)[:60]} in {time.time() - t0:.1f}s  {url}")