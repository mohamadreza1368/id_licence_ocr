"""نقطه‌ی ورود اجرای سرور API و داشبورد به‌صورت پایتونی.

اجرا:
    python run.py
    python run.py --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import argparse

import uvicorn

from src import settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="اجرای سرور FastAPI استخراج کارت ملی")
    parser.add_argument("--host", default=settings.HOST, help=f"آدرس bind (پیش‌فرض {settings.HOST})")
    parser.add_argument("--port", type=int, default=settings.PORT, help=f"پورت سرور (پیش‌فرض {settings.PORT})")
    parser.add_argument("--reload", action="store_true", help="بارگذاری مجدد خودکار هنگام توسعه")
    args = parser.parse_args(argv)

    uvicorn.run("src.api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
