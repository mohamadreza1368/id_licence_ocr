"""یافتن یک registry host-based سالم (manifest + blob) برای ایمیج پایه python."""
import time
import urllib.request
import urllib.error

ACCEPT = ", ".join(
    [
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.index.v1+json",
    ]
)
DIGEST = "sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712"

HOSTS = [
    "registry.ime.co.ir",
    "dockerhub.repo.ime.co.ir",
    "dockerhub.ime.co.ir",
    "docker.jamko.ir",
    "docker.mobinhost.com",
    "docker.liara.ir",
    "docker.cdn.ir",
]

for host in HOSTS:
    man = f"https://{host}/v2/library/python/manifests/3.12-slim"
    t0 = time.time()
    try:
        req = urllib.request.Request(man, headers={"Accept": ACCEPT, "User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=12) as r:
            r.read()
            man_ok = f"manifest {r.status} ({time.time()-t0:.1f}s)"
    except urllib.error.HTTPError as e:
        man_ok = f"manifest H{e.code}"
    except Exception as e:
        man_ok = f"manifest {type(e).__name__}"
    blob = f"https://{host}/v2/library/python/blobs/{DIGEST}"
    t1 = time.time()
    try:
        req = urllib.request.Request(blob, headers={"Range": "bytes=0-65535", "User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=12) as r:
            data = r.read(65536)
            blob_ok = f"blob {len(data)}B ({time.time()-t1:.1f}s)"
    except urllib.error.HTTPError as e:
        blob_ok = f"blob H{e.code}"
    except Exception as e:
        blob_ok = f"blob {type(e).__name__}"
    print(f"{host:28} {man_ok:26} {blob_ok}")