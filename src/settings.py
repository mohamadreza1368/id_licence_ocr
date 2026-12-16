"""تنظیمات مرکزی پروژه.

مقادیر از متغیرهای محیطی / فایل .env خوانده می‌شوند و در صورت نبود،
مقدار پیش‌فرض دارند.
"""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

# --- مسیرهای داده ---------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
IMAGES_DIR = DATA_DIR / "images"    # ورودی‌ها: عکس/فریم ذخیره‌شده
OUTPUTS_DIR = DATA_DIR / "outputs"  # خروجی vLLM: یک JSON به نام هر تصویر

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# --- اتصال به vLLM ---------------------------------------------------------
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")
VLLM_MODEL = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
# مهلت هر درخواست (ثانیه) — برای مدل‌های بزرگ/کند مقدار بیشتری بگذارید
VLLM_TIMEOUT = float(os.getenv("VLLM_TIMEOUT", "300"))

# --- دوربین ----------------------------------------------------------------
WEBCAM_DEVICE_INDEX = int(os.getenv("WEBCAM_DEVICE_INDEX", "0"))

# --- امنیت ------------------------------------------------------------------
# اگر تنظیم شود، مسیرهای /extract* و /outputs* با هدر X-API-key محافظت می‌شوند
API_KEY = os.getenv("API_KEY", "")
# سقف حجم آپلود (مگابایت) — جلوگیری از DoS حافظه/دیسک
MAX_UPLOAD_IMAGE_MB = int(os.getenv("MAX_UPLOAD_IMAGE_MB", "10"))
MAX_UPLOAD_VIDEO_MB = int(os.getenv("MAX_UPLOAD_VIDEO_MB", "500"))
# روی HTTPS مقدار ۱ بدهید تا کوکی نشست فقط روی TLS ارسال شود
SECURE_COOKIES = os.getenv("SECURE_COOKIES", "0") == "1"
# قفل موقت لاگین پس از N شکست پیاپی (ضد brute-force)
LOGIN_MAX_FAILURES = int(os.getenv("LOGIN_MAX_FAILURES", "5"))
LOGIN_LOCKOUT_SECONDS = int(os.getenv("LOGIN_LOCKOUT_SECONDS", "300"))

# --- سرور API ---------------------------------------------------------------
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))

# --- داشبورد ----------------------------------------------------------------
DASHBOARD_USERNAME = os.getenv("DASHBOARD_USERNAME", "admin")
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "admin")

SECRET_KEY = os.getenv("SECRET_KEY", "")
if not SECRET_KEY:
    # بدون کلید ثابت، نشست‌ها با هر ری‌استارت باطل می‌شوند
    SECRET_KEY = secrets.token_hex(32)
    print(
        "هشدار: SECRET_KEY در .env تنظیم نشده؛ یک کلید موقت ساخته شد "
        "(نشست‌های داشبورد با ری‌استارت باطل می‌شوند).",
        file=sys.stderr,
    )