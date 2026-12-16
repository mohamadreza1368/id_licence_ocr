"""کشف registry/pip سالم روی همین سرور + نوشتن در .env (فقط stdlib).

اجرا روی سرور مقصد:
    python3 scripts/probe_base_registry.py            # فقط گزارش
    python3 scripts/probe_base_registry.py --write-env # گزارش + اعمال در .env

هیچ پیش‌فرضی از بیرون فرض نمی‌کند: همان‌جا DNS/manifest/blob را تست می‌کند
و اولین گزینه‌ی سالم (با اولویت دامنه‌های داخلی ime.co.ir) را پیشنهاد/اعمال
می‌کند. بعد از آن فقط docker compose build کافی است.
"""
from __future__ import annotations

import re
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ACCEPT = ", ".join(
    [
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.index.v1+json",
    ]
)
TAG = "3.12-slim"
BLOB = "sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712"

DOCKER_HOSTS = [
    "dockerhub.ime.co.ir",
    "dockerhub.repo.ime.co.ir",
    "docker.repo.ime.co.ir",
    "registry.ime.co.ir",
    "repo.ime.co.ir",
    "docker.arvancloud.ir",
    "docker.jamko.ir",
    "docker.mobinhost.com",
    "docker.liara.ir",
    "docker.cdn.ir",
    "registry-1.docker.io",
]
PYPI_INDEXES = [
    "https://pypi.repo.ime.co.ir/repository/pypi-group/simple",
    "https://repo.ime.co.ir/repository/pypi-group/simple",
    "https://pypi.org/simple",
]


def http_status(url: str, headers: dict | None = None, timeout: int = 10) -> str:
    try:
        req = urllib.request.Request(url, headers=headers or {"User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read(4096)
            return str(r.status)
    except urllib.error.HTTPError as e:
        return f"H{e.code}"
    except Exception:
        return "ERR"


def probe_docker(host: str) -> tuple[str, str, str]:
    t0 = time.time()
    try:
        socket.getaddrinfo(host, 443)
        dns = f"ok {time.time() - t0:.1f}s"
    except Exception:
        return ("NXDOMAIN", "-", "-")
    man = http_status(
        f"https://{host}/v2/library/python/manifests/{TAG}", {"Accept": ACCEPT}
    )
    blob = http_status(
        f"https://{host}/v2/library/python/blobs/{BLOB}",
        {"Range": "bytes=0-65535"},
    )
    return dns, man, blob


def pick_docker() -> str | None:
    usable = []
    for host in DOCKER_HOSTS:
        dns, man, blob = probe_docker(host)
        good = man == "200" and blob in ("200", "206")
        print(f"  docker  {host:28} dns={dns:10} manifest={man:5} blob={blob:5}"
              + ("  <== usable" if good else ""))
        if good:
            usable.append(host)
    internal = [h for h in usable if h.endswith("ime.co.ir")]
    return (internal or usable or [None])[0]


def pick_pypi() -> str | None:
    usable = []
    for url in PYPI_INDEXES:
        st = http_status(url + "/pip/")
        good = st == "200"
        print(f"  pip     {url:56} {st:5}" + ("  <== usable" if good else ""))
        if good:
            usable.append(url)
    internal = [u for u in usable if "ime.co.ir" in u]
    return (internal or usable or [None])[0]


def probe_apt() -> None:
    """بررسی دسترسی میزبان به آینه‌ی APT و وضعیت DNS سیستم."""
    apt_base = "https://linux.repo.ime.co.ir/repository/debian"
    try:
        ip = socket.gethostbyname("linux.repo.ime.co.ir")
    except Exception:
        ip = "NXDOMAIN"
    trixie = http_status(f"{apt_base}/dists/trixie/InRelease")
    bookworm = http_status(f"{apt_base}/dists/bookworm/InRelease")
    print(f"  apt     linux.repo.ime.co.ir         ip={ip:15} trixie={trixie:5} bookworm={bookworm:5}")
    resolv = Path("/etc/resolv.conf")
    if resolv.exists():
        lines = [l.strip() for l in resolv.read_text(errors="ignore").splitlines() if l.strip().startswith("nameserver")]
        print(f"  host    /etc/resolv.conf: {', '.join(lines) or 'empty'}")
        if any("127.0.0.53" in l for l in lines):
            print("  [!] systemd-resolved (127.0.0.53) فعال است: BuildKit داخل کانتینر به 8.8.8.8 برمی‌گردد؛")
            print("      در /etc/docker/daemon.json مقدار {\"dns\": [\"<IP-DNS-داخلی>\"]} بگذارید و docker را restart کنید.")


def set_env(path: Path, key: str, value: str) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    pattern = re.compile(rf"^{key}=.*$", re.MULTILINE)
    if pattern.search(text):
        text = pattern.sub(f"{key}={value}", text)
    else:
        text = (text.rstrip("\n") + ("\n" if text else "") + f"{key}={value}\n")
    path.write_text(text, encoding="utf-8")


def main() -> int:
    write_env = "--write-env" in sys.argv
    print("پروب registry ایمیج پایه:")
    reg = pick_docker()
    print("پروب ایندکس pip:")
    pip = pick_pypi()
    print("پروب آینه‌ی APT و DNS میزبان:")
    probe_apt()

    if not reg:
        print("\nهیچ registry host-based سالمی از این سرور پیدا نشد.")
        print("راه‌ها: docker save/load از سرور دیگر، یا هماهنگی DNS/registry با تیم شبکه.")
        return 1

    print(f"\nREGISTRY_PREFIX={reg}/")
    if pip:
        print(f"PIP_INDEX_URL={pip}")

    if write_env:
        env = Path(__file__).resolve().parent.parent / ".env"
        set_env(env, "REGISTRY_PREFIX", f"{reg}/")
        if pip:
            set_env(env, "PIP_INDEX_URL", pip)
        print(f"\nاعمال شد در {env} — حالا docker compose build --no-cache")
    else:
        print("\nبرای اعمال خودکار در .env:  python3 scripts/probe_base_registry.py --write-env")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())