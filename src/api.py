"""API با FastAPI برای استخراج اطلاعات کارت ملی از طریق vLLM.

اجرا:
    uvicorn src.api:app --host 0.0.0.0 --port 8080

مسیرها:
    GET  /health                 وضعیت سرویس (حداقلی، بدون جزئیات داخلی)
    POST /extract                آپلود فایل تصویر (multipart, فیلد "file")
    POST /extract/video          آپلود فایل ویدیو؛ استخراج فریم و پردازش تک‌تک
    POST /extract/base64         JSON با {"image_base64": "...", "filename?" : "..."}
    GET  /outputs                فهرست خروجی‌های ذخیره‌شده
    GET  /outputs/{name}         خواندن یک خروجی JSON

امنیت:
    - اگر API_KEY در .env تنظیم شود، مسیرهای /extract* و /outputs* با هدر
      X-API-key (یا نشست معتبر داشبورد) محافظت می‌شوند.
    - سقف حجم آپلود (MAX_UPLOAD_IMAGE_MB / MAX_UPLOAD_VIDEO_MB).
    -هدرهای امنیتی (CSP، X-Frame-Options، nosniff، Referrer-Policy) روی همه پاسخ‌ها.
    - نام خروجی‌ها فقط basename مجاز است (مقاوم در برابر path traversal).
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import auth, settings
from .capture import is_video, iter_input_images
from .dashboard import router as dashboard_router
from .pipeline import process_image
from .storage import INPUTS_DIR, save_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="National ID Card OCR (vLLM)", version="1.2.0", docs_url=None, redoc_url=None)
app.include_router(dashboard_router)

# فونت‌ها و assetهای استاتیک داشبورد (وزیرمتن و ...)
app.mount(
    "/static",
    StaticFiles(directory=Path(__file__).parent / "static"),
    name="static",
)

_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "object-src 'none'"
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """هدرهای پایه امنیتی روی همه‌ی پاسخ‌ها."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Content-Security-Policy", _CSP)
    return response


async def require_api_key(request: Request) -> None:
    """اگر API_KEY تنظیم شده باشد، هدر X-API-key یا نشست داشبورد لازم است."""
    if not settings.API_KEY:
        return
    supplied = request.headers.get("x-api-key", "")
    if supplied and hmac.compare_digest(supplied, settings.API_KEY):
        return
    if auth.verify_session(request.cookies.get(auth.SESSION_COOKIE)):
        return
    raise HTTPException(401, "missing or invalid API key")


async def read_limited(file: UploadFile, max_mb: int) -> bytes:
    """خواندن استریمی آپلود با سقف حجم (جلوگیری از DoS حافظه/دیسک)."""
    limit = max_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(413, f"file too large (limit {max_mb} MB)")
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(400, "empty file")
    return b"".join(chunks)


ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"}


class Base64Request(BaseModel):
    image_base64: str
    filename: str | None = None


@app.get("/docs", include_in_schema=False)
def custom_swagger_ui():
    """مستندات آفلاین Swagger UI با فایل‌های محلی بدون نیاز به CDN."""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url or "/openapi.json",
        title=f"{app.title} - Docs",
        swagger_js_url="/static/swagger/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger/swagger-ui.css",
        swagger_favicon_url="data:image/svg+xml,",
    )


@app.get("/health")
def health() -> dict:
    # عمدتاً حداقلی: topology داخلی (آدرس/مدل vLLM) لو نرود
    return {"status": "ok"}


@app.post("/extract", dependencies=[Depends(require_api_key)])
async def extract_upload(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(415, f"unsupported content type: {file.content_type}")
    data = await read_limited(file, settings.MAX_UPLOAD_IMAGE_MB)

    ext = "." + (file.filename.rsplit(".", 1)[-1].lower() if file.filename and "." in file.filename else "jpg")
    image_path = save_image(data, name=file.filename, ext=ext)
    try:
        return process_image(image_path)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.post("/extract/video", dependencies=[Depends(require_api_key)])
async def extract_video(
    file: UploadFile = File(...),
    every_seconds: float = Form(1.0),
    max_frames: int | None = Form(None),
) -> dict:
    """آپلود ویدیو؛ فریم‌ها با فاصله‌ی زمانی مشخص استخراج و هر فریم پردازش می‌شود."""
    filename = file.filename or ""
    content_type = file.content_type or ""
    if not content_type.startswith("video/") and not is_video(filename):
        raise HTTPException(415, f"unsupported content type: {content_type or 'unknown'}")

    data = await read_limited(file, settings.MAX_UPLOAD_VIDEO_MB)

    suffix = Path(filename).suffix.lower()
    if suffix not in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"):
        suffix = ".mp4"

    from datetime import datetime

    from .storage import _slug

    stem = _slug(filename) if filename else "video"
    video_path = INPUTS_DIR / f"{stem}_{datetime.now():%Y%m%d_%H%M%S_%f}{suffix}"
    video_path.write_bytes(data)
    logger.info("video saved: %s", video_path)

    results: list[dict] = []
    count = 0
    for image_path in iter_input_images(video_path, every_seconds=max(0.1, every_seconds)):
        try:
            results.append(process_image(image_path))
        except Exception as exc:  # noqa: BLE001
            results.append({"image": str(image_path), "status": "failed", "error": str(exc)})
        count += 1
        if max_frames is not None and count >= max_frames:
            break

    return {"video": video_path.name, "frames": len(results), "results": results}


@app.post("/extract/base64", dependencies=[Depends(require_api_key)])
def extract_base64(request: Base64Request) -> dict:
    # سقف معادل سقف آپلود تصویر (base64 حدود ۴/۳ حجم اصلی است)
    max_chars = int(settings.MAX_UPLOAD_IMAGE_MB * 1024 * 1024 * 4 / 3)
    if len(request.image_base64) > max_chars:
        raise HTTPException(413, f"payload too large (limit {settings.MAX_UPLOAD_IMAGE_MB} MB)")
    try:
        data = base64.b64decode(request.image_base64, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, "invalid image_base64") from exc

    image_path = save_image(data, name=request.filename)
    try:
        return process_image(image_path)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/outputs", dependencies=[Depends(require_api_key)])
def list_outputs() -> dict:
    names = sorted(p.name for p in settings.OUTPUTS_DIR.glob("*.json"))
    return {"count": len(names), "outputs": names}


@app.get("/outputs/{name}", dependencies=[Depends(require_api_key)])
def get_output(name: str) -> dict:
    # فقط basename مجاز — جلوی path traversal (مثل ..%2f..%2f.env) گرفته می‌شود
    if not name or name in {".", ".."} or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "invalid name")
    if not name.endswith(".json"):
        name += ".json"
    root = settings.OUTPUTS_DIR.resolve()
    path = (root / name).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404, "output not found")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        raise HTTPException(422, "output is not valid JSON")