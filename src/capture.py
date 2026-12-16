"""منابع دریافت تصویر: وب‌کم، فایل تصویر، یا ویدیو (استخراج فریم)."""
from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import cv2

from . import settings
from .storage import save_image

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


# --- وب‌کم ------------------------------------------------------------------

def capture_from_webcam(
    device_index: int | None = None,
    warmup_frames: int = 10,
    save: bool = True,
) -> Path:
    """یک فریم از وب‌کم می‌گیرد و (در صورت save) در data/images ذخیره می‌کند.

    با open_cv2 فقط یک فریم می‌خواند؛ برای گرفتن فریم با کلید، از
    capture_from_webcam_interactive استفاده کنید.
    """
    index = settings.WEBCAM_DEVICE_INDEX if device_index is None else device_index
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"وب‌کم با اندیس {index} باز نشد.")
    try:
        for _ in range(warmup_frames):  # چند فریم اول برای تنظیم نور
            cap.read()
        ok, frame = cap.read()
    finally:
        cap.release()

    if not ok or frame is None:
        raise RuntimeError("خواندن فریم از وب‌کم ناموفق بود.")

    if not save:
        raise ValueError("capture_from_webcam همیشه تصویر را ذخیره می‌کند.")
    return save_image(cv2.imencode(".jpg", frame)[1].tobytes(), name="webcam")


def capture_from_webcam_interactive(device_index: int | None = None) -> Path:
    """پنجره‌ی زنده باز می‌کند؛ با Space فریم بگیر و با q خارج شو."""
    index = settings.WEBCAM_DEVICE_INDEX if device_index is None else device_index
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"وب‌کم با اندیس {index} باز نشد.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("خواندن فریم از وب‌کم ناموفق بود.")
            cv2.imshow("Webcam - Space: capture | q: quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                path = save_image(cv2.imencode(".jpg", frame)[1].tobytes(), name="webcam")
                logger.info("فریم ذخیره شد: %s", path)
                return path
            if key == ord("q"):
                raise KeyboardInterrupt("کاربر پنجره وب‌کم را بست.")
    finally:
        cv2.destroyAllWindows()
        cap.release()


# --- ویدیو ------------------------------------------------------------------

def extract_frames(
    video_path: str | Path,
    every_seconds: float = 1.0,
    max_frames: int | None = None,
) -> Iterator[Path]:
    """فریم‌های ویدیو را با فاصله‌ی زمانی مشخص استخراج و ذخیره می‌کند.

    هر فریم مثل یک ورودی مستقل در data/images ذخیره و مسیرش yield می‌شود.
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"ویدیو {video_path} باز نشد.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(fps * every_seconds))
    stem = video_path.stem
    count = 0
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % step == 0:
                ext = ".jpg"
                path = save_image(
                    cv2.imencode(ext, frame)[1].tobytes(),
                    name=f"{stem}_f{frame_index:06d}",
                    ext=ext,
                )
                yield path
                count += 1
                if max_frames is not None and count >= max_frames:
                    return
            frame_index += 1
    finally:
        cap.release()


def iter_input_images(source: str | Path, every_seconds: float = 1.0) -> Iterator[Path]:
    """ورودی را نرمال می‌کند:
    - فایل تصویر -> همان فایل
    - فایل ویدیو -> فریم‌های استخراج‌شده
    """
    source = Path(source)
    if is_image(source):
        yield source
    elif is_video(source):
        yield from extract_frames(source, every_seconds=every_seconds)
    else:
        raise ValueError(f"پسوند فایل پشتیبانی نمی‌شود: {source.name}")