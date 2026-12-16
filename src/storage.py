"""ذخیره‌سازی ورودی‌ها (تصاویر) و خروجی‌ها (JSON به نام تصویر).

ساختار:
    data/
      images/   <- همه‌ی تصاویر (آپلود، وب‌کم، فریم ویدیو)
      outputs/  <- outputs/<same-name>.json
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from . import settings
from .schema import dumps_card

_SAFE_NAME = re.compile(r"[^A-Za-z0-9\u0600-\u06FF_-]+")

# ویدیوهای آپلودشده این‌جا نگه داشته می‌شوند (فریم‌ها در images/)
INPUTS_DIR = settings.DATA_DIR / "inputs"
INPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _slug(name: str) -> str:
    name = _SAFE_NAME.sub("-", Path(name).stem).strip("-") or "image"
    return name


def timestamp_name(prefix: str = "capture") -> str:
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"


def save_image(data: bytes, name: str | None = None, ext: str = ".jpg") -> Path:
    """ذخیره‌ی بایت‌های یک تصویر در data/images و برگرداندن مسیر آن."""
    stem = _slug(name) if name else timestamp_name()
    path = settings.IMAGES_DIR / f"{stem}{ext}"
    # اگر نام تکراری بود، پسوند زمان‌دار می‌گیرد
    if path.exists():
        path = settings.IMAGES_DIR / f"{stem}_{datetime.now():%H%M%S_%f}{ext}"
    path.write_bytes(data)
    return path


def save_image_from_path(source: str | Path) -> Path:
    """کپی یک فایل تصویری موجود (CLI/آپلود) به data/images."""
    source = Path(source)
    return save_image(source.read_bytes(), name=source.stem, ext=source.suffix or ".jpg")


def output_path_for(image_path: str | Path) -> Path:
    """مسیر JSON خروجی: outputs/<نام-تصویر>.json"""
    return settings.OUTPUTS_DIR / f"{_slug(image_path)}.json"


def save_output(image_path: str | Path, card: dict[str, str]) -> Path:
    """ذخیره‌ی خروجی vLLM به‌صورت JSON با نام تصویر."""
    path = output_path_for(image_path)
    path.write_text(dumps_card(card) + "\n", encoding="utf-8")
    return path


def load_output(image_path: str | Path) -> dict[str, str]:
    return json.loads(output_path_for(image_path).read_text(encoding="utf-8"))