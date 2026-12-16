"""احراز هویدگی داشبورد: cookie نشست امضاشده + مقایسه‌ی امن رمز."""
from __future__ import annotations

import hmac

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from . import settings

SESSION_COOKIE = "nid_session"
SESSION_MAX_AGE_SECONDS = 8 * 3600  # ۸ ساعت

_serializer = URLSafeTimedSerializer(settings.SECRET_KEY, salt="dashboard-session")


def create_session(username: str) -> str:
    return _serializer.dumps({"user": username})


def verify_session(token: str | None) -> dict | None:
    if not token:
        return None
    try:
        return _serializer.loads(token, max_age=SESSION_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return None


def check_credentials(username: str, password: str) -> bool:
    return hmac.compare_digest(username or "", settings.DASHBOARD_USERNAME) and hmac.compare_digest(
        password or "", settings.DASHBOARD_PASSWORD
    )