"""CLI پروژه.

نمونه‌ها:
    python cli.py --webcam                     # گرفتن فریم از وب‌کم (خودکار)
    python cli.py --webcam --interactive       # پنجره زنده؛ Space = عکاسی
    python cli.py --image path/to/card.jpg     # یک فایل تصویر
    python cli.py --video path/to/card.mp4     # همه‌ی فریم‌های ویدیو
    python cli.py --video card.mp4 --every 2   # هر ۲ ثانیه یک فریم
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src import capture, settings
from src.pipeline import process_image, process_source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="استخراج اطلاعات کارت ملی از تصویر با vLLM")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--webcam", action="store_true", help="گرفتن تصویر از وب‌کم")
    group.add_argument("--image", type=Path, help="فایل تصویر ورودی")
    group.add_argument("--video", type=Path, help="فایل ویدیو ورودی (استخراج فریم)")

    parser.add_argument("--interactive", action="store_true",
                        help="با وب‌کم: پنجره زنده باز شود و با Space فریم بگیرید")
    parser.add_argument("--device", type=int, default=None, help="اندیس وب‌کم (پیش‌فرض 0)")
    parser.add_argument("--every", type=float, default=1.0,
                        help="فاصله‌ی زمانی فریم‌گیری از ویدیو بر حسب ثانیه (پیش‌فرض 1)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="حداکثر تعداد فریم برای ویدیو")
    parser.add_argument("--quiet", action="store_true", help="فقط JSON را چاپ کن")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.quiet:
        logging.getLogger("src").setLevel(logging.WARNING)

    try:
        if args.webcam:
            if args.interactive:
                image_path = capture.capture_from_webcam_interactive(args.device)
            else:
                image_path = capture.capture_from_webcam(args.device)
            result = process_image(image_path)
            results = [result]
        elif args.image is not None:
            results = list(process_source(args.image))
        else:  # video
            results = []
            for result in process_source(args.video, every_seconds=args.every):
                results.append(result)
                if args.max_frames is not None and len(results) >= args.max_frames:
                    break
    except (RuntimeError, ValueError, KeyboardInterrupt) as exc:
        print(f"خطا: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nتصاویر: {settings.IMAGES_DIR}", file=sys.stderr)
    print(f"خروجی‌ها: {settings.OUTPUTS_DIR}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())