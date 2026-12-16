"""خط لوله‌ی اصلی: تصویر ورودی -> vLLM -> ذخیره‌ی JSON خروجی."""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path

from . import settings, stats, vllm_client
from .capture import iter_input_images
from .storage import save_image_from_path, save_output

logger = logging.getLogger(__name__)


def process_image(image_path: str | Path) -> dict:
    """یک تصویر را پردازش می‌کند.

    اگر تصویر هنوز در data/images نباشد، اول آن را آنجا کپی می‌کند
    (تا همه‌ی ورودی‌ها در یک فولدر باشند)، سپس خروجی JSON را
    با نام همان تصویر در data/outputs ذخیره می‌کند.
    مدت زمان پردازش در آمار داشبورد ثبت می‌شود.

    خروجی: {"image": <مسیر تصویر>, "output": <مسیر JSON>, "card": <dict>, "elapsed_ms": ...}
    """
    image_path = Path(image_path)
    if image_path.parent.resolve() != settings.IMAGES_DIR.resolve():
        image_path = save_image_from_path(image_path)

    started = time.perf_counter()
    try:
        card = vllm_client.extract_card(image_path)
    except Exception as exc:
        stats.record(image_path, "failed", (time.perf_counter() - started) * 1000, error=str(exc))
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000

    output_path = save_output(image_path, card)
    stats.record(image_path, "success", elapsed_ms, card=card, output_path=output_path)
    logger.info("خروجی %s ذخیره شد (%.0f ms).", output_path, elapsed_ms)

    return {
        "image": str(image_path),
        "output": str(output_path),
        "card": card,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def process_source(source: str | Path, every_seconds: float = 1.0) -> Iterator[dict]:
    """پردازش ورودیِ تصویر یا ویدیو (فریم‌به‌فریم)."""
    for image_path in iter_input_images(source, every_seconds=every_seconds):
        yield process_image(image_path)