"""دانلود کامل blob 12.12MB از proxyهای مختلف برای انتخاب مسیر پایه‌ی سالم."""
import time
import urllib.request

DIGEST = "sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712"
PROXIES = [
    "docker.jamko.ir-proxy",
    "docker.mobinhost.com-proxy",
    "docker.liara.ir-proxy",
    "docker.cdn.ir-proxy",
]

for p in PROXIES:
    url = f"https://repo.ime.co.ir/repository/{p}/v2/library/python/blobs/{DIGEST}"
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            total = 0
            while chunk := r.read(1 << 20):
                total += len(chunk)
            dt = time.time() - t0
            print(f"OK  {p}: {total/1e6:.2f} MB in {dt:.1f}s ({total/1e6/dt:.1f} MB/s)")
    except Exception as e:
        print(f"NO  {p}: {type(e).__name__} {str(e)[:50]} ({time.time()-t0:.1f}s)")