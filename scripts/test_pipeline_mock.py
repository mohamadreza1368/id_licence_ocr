"""تست end-to-end خط لوله با سرور ماک vLLM (بدون GPU).

اجرا:  python scripts/test_pipeline_mock.py [مسیر-تصویر]
پیش‌فرض تصویر: D:\\my projects\\test\\id-card-rotated.jpg
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# آدرس ماک قبل از وارد کردن src تنظیم می‌شود (settings در import خوانده می‌شود)
os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:8123/v1"
os.environ.setdefault("VLLM_MODEL", "mock-vision")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import settings, stats  # noqa: E402
from src.pipeline import process_image  # noqa: E402
from src.storage import load_output  # noqa: E402

EXPECTED_FIELDS = ["نام", "نام خانوادگی", "نام پدر", "شماره ملی", "تاریخ تولد", "پایان اعتبار"]


def main() -> int:
    image = sys.argv[1] if len(sys.argv) > 1 else r"D:\my projects\test\id-card-rotated.jpg"
    image = Path(image)
    if not image.exists():
        print(f"تصویر پیدا نشد: {image}")
        return 1

    print(f"base_url : {settings.VLLM_BASE_URL}")
    print(f"model    : {settings.VLLM_MODEL}")
    print(f"image    : {image}")

    result = process_image(image)

    card = result["card"]
    assert list(card.keys()) == EXPECTED_FIELDS, f"wrong fields: {list(card.keys())}"
    assert card["نام"] == "علی" and card["شماره ملی"] == "0073351271", f"wrong values: {card}"

    saved = load_output(result["output"])
    assert saved == card, "saved JSON differs from returned card"

    print(f"image    -> {result['image']}")
    print(f"output   -> {result['output']}")
    print(f"elapsed  -> {result['elapsed_ms']} ms")
    print(f"card     -> {card}")
    print("E2E MOCK TEST OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())