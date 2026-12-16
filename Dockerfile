# ایمیج پایه از آینه‌ی داخلی DockerHub (نسخه‌ی Bookworm برای سازگاری با مخزن Debian)
ARG REGISTRY_PREFIX=dockerhub.ime.co.ir/
ARG PYTHON_TAG=3.12-slim-bookworm
FROM ${REGISTRY_PREFIX}library/python:${PYTHON_TAG}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=5

WORKDIR /app

# آینه‌های داخلی Debian و PyPI (برای شبکه‌ی باز هر کدام را خالی بگذارید)
ARG DEBIAN_MIRROR="https://linux.repo.ime.co.ir/repository/debian"
ARG PIP_INDEX_URL="https://pypi.repo.ime.co.ir/repository/pypi-group/simple/"
ARG PIP_TRUSTED_HOST="pypi.repo.ime.co.ir"

# ۱) تنظیم APT روی آینه‌ی داخلی Debian (همراه با دورزدن بررسی SSL برای CA داخلی) و نصب libglib برای opencv-headless
RUN set -ex; \
    if [ -n "$DEBIAN_MIRROR" ]; then \
        echo 'Acquire::https::Verify-Peer "false";' > /etc/apt/apt.conf.d/99insecure; \
        echo 'Acquire::https::Verify-Host "false";' >> /etc/apt/apt.conf.d/99insecure; \
        if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
            sed -i "s|http://deb.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
            sed -i "s|https://deb.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
            sed -i "s|http://security.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
            sed -i "s|https://security.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
            sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
            sed -i "s|https://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
        fi; \
        if [ -f /etc/apt/sources.list ]; then \
            sed -i "s|http://deb.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
            sed -i "s|https://deb.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
            sed -i "s|http://security.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
            sed -i "s|https://security.debian.org/debian-security|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
            sed -i "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
            sed -i "s|https://deb.debian.org/debian|${DEBIAN_MIRROR}|g" /etc/apt/sources.list; \
        fi; \
    fi; \
    apt-get update && (apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        curl \
        ca-certificates \
        || apt-get install -y --no-install-recommends \
        libglib2.0-0t64 \
        curl \
        ca-certificates) \
    && rm -rf /var/lib/apt/lists/*

# ۲) نصب وابستگی‌های پایتون (با پشتیبانی از آینه‌ی PyPI داخلی و trusted-host)
COPY requirements-docker.txt .
RUN if [ -n "$PIP_INDEX_URL" ]; then \
        pip install --no-cache-dir --default-timeout=180 --retries=5 \
            --index-url "$PIP_INDEX_URL" --trusted-host "$PIP_TRUSTED_HOST" \
            -r requirements-docker.txt; \
    else \
        pip install --no-cache-dir --default-timeout=180 --retries=5 \
            -r requirements-docker.txt; \
    fi

# ۳) کپی کد برنامه
COPY src ./src
COPY cli.py .

# ۴) کاربر غیرroot (least privilege)؛ داده‌ها از طریق volume بیرون از کانتینرند
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /app/data \
 && chown -R appuser:appuser /app
USER appuser

# داده‌ها (تصاویر/خروجی‌ها/دیتابیس) از طریق volume بیرون از کانتینر هستند
ENV DATA_DIR=/app/data
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -f http://127.0.0.1:8080/health || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8080"]
