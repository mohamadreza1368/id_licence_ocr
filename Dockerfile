# پیشوند رجیستری ایمیج پایه — host-based (ریشه‌ی /v2) تا با گرامر FROM داکر سازگار باشد.
# نکته: مسیرهای path-mounted Nexus (repo.ime.co.ir/repository/<name>/...) با FROM کار
# نمی‌کنند چون داکر /v2 را مستقیم بعد از host می‌گذارد؛ حتماً از endpoint host-based استفاده کنید.
# پیش‌فرض: dockerhub.ime.co.ir — شبکه‌ی باز؟ خالی کنید:  --build-arg REGISTRY_PREFIX=
ARG REGISTRY_PREFIX=dockerhub.ime.co.ir/
FROM ${REGISTRY_PREFIX}library/python:3.12-slim

# آینه‌ی APT دبیان (پیش‌فرض: Nexus داخلی IME)
# برای بازگشت به مخزن پیش‌فرض دبیان: --build-arg APT_MIRROR=
ARG APT_MIRROR=https://linux.repo.ime.co.ir/repository/debian

# libglib برای opencv-headless؛ کش apt بعد از نصب پاک می‌شود
RUN if [ -n "$APT_MIRROR" ]; then \
      . /etc/os-release && \
      rm -f /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources && \
      printf 'deb %s %s main\n' "$APT_MIRROR" "$VERSION_CODENAME" \
        > /etc/apt/sources.list; \
    fi \
 && (apt-get update -o APT::Update::Error-Mode=any || { echo "--- /etc/resolv.conf ---"; cat /etc/resolv.conf; exit 1; }) \
 && (apt-get install -y --no-install-recommends libglib2.0-0 || apt-get install -y --no-install-recommends libglib2.0-0t64) \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# آینه‌ی pip پیش‌فرض: Nexus داخلی IME (برای شبکه‌های بسته به PyPI)
# برای بازگشت به PyPI رسمی: --build-arg PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_INDEX_URL=https://pypi.repo.ime.co.ir/repository/pypi-group/simple
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -i "$PIP_INDEX_URL" -r requirements-docker.txt

COPY src ./src
COPY cli.py .

# کاربر غیرroot (least privilege)؛ داده‌ها از طریق volume بیرون از کانتینرند
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /app/data \
 && chown -R appuser:appuser /app
USER appuser

# داده‌ها (تصاویر/خروجی‌ها/دیتابیس) از طریق volume بیرون از کانتینر هستند
ENV DATA_DIR=/app/data
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4)"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8080"]