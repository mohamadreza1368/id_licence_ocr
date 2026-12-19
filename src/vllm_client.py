"""کلاینت vLLM: ارسال تصویر و دریافت JSON با فرمت ثابت."""
from __future__ import annotations

import base64
import logging
from pathlib import Path

from openai import OpenAI

from . import settings
from .prompt import INSTRUCTION
from .schema import OutputFormatError, parse_card_json

logger = logging.getLogger(__name__)

_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=settings.VLLM_BASE_URL,
            api_key=settings.VLLM_API_KEY,
            timeout=settings.VLLM_TIMEOUT,
        )
    return _client


def encode_image(image_path: str | Path) -> str:
    """کدگذاری base64 تصویر برای ارسال به‌صورت data URL."""
    path = Path(image_path)
    suffix = path.suffix.lower().lstrip(".") or "jpeg"
    if suffix in ("jpg", "jpeg"):
        suffix = "jpeg"
    if suffix not in ("png", "jpeg", "webp", "gif", "bmp"):
        suffix = "jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{suffix};base64,{data}"


def extract_card(image_path: str | Path) -> dict[str, str]:
    """تصویر را به vLLM می‌فرستد و خروجی را به فرمت ثابت برمی‌گرداند."""
    image_url = encode_image(image_path)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": INSTRUCTION},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }
    ]

    last_error: Exception | None = None
    for attempt in range(settings.MAX_RETRIES + 1):
        raw = ""
        finish_reason = None
        try:
            response = get_client().chat.completions.create(
                model=settings.VLLM_MODEL,
                messages=messages,
                #guided_json=...,  # در صورت پشتیبانی vLLM می‌توانید اسکیما را هم اضافه کنید
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=2048,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            raw = choice.message.content or ""
            return parse_card_json(raw)
        except OutputFormatError as exc:
            last_error = exc
            logger.warning(
                "تلاش %d/%d برای %s ناموفق بود: %s (finish_reason=%s, raw=%r)",
                attempt + 1,
                settings.MAX_RETRIES + 1,
                Path(image_path).name,
                exc,
                finish_reason,
                raw[:300],
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning(
                "تلاش %d/%d برای %s ناموفق بود: %s",
                attempt + 1,
                settings.MAX_RETRIES + 1,
                Path(image_path).name,
                exc,
            )

    raise RuntimeError(f"استخراج اطلاعات از {Path(image_path).name} ناموفق بود.") from last_error