# استخراج اطلاعات کارت ملی با vLLM

پروژه‌ای پایتونی که تصویر (وب‌کم، فایل تصویر یا ویدیو) را به یک سرور
vLLM با API سازگار OpenAI می‌فرستد و خروجی را **دقیقاً** با فرمت JSON
زیر برمی‌گرداند و ذخیره می‌کند:

```json
{
  "نام": "",
  "نام خانوادگی": "",
  "نام پدر": "",
  "شماره ملی": "",
  "تاریخ تولد": "",
  "پایان اعتبار": ""
}
```

## ساختار پروژه

```
national_id_ocr/
├── cli.py               # رابط خط فرمان (وب‌کم / تصویر / ویدیو)
├── requirements.txt
├── .env.example         # کپی کنید به .env و مقادیر را تنظیم کنید
├── src/
│   ├── settings.py      # تنظیمات و مسیرها
│   ├── prompt.py        # پرامپت ثابت + تعریف دقیق فیلدها
│   ├── schema.py        # پارس/اعتبارسنجی/نرمال‌سازی خروجی JSON
│   ├── vllm_client.py   # ارسال تصویر به vLLM
│   ├── storage.py       # ذخیره‌ی تصاویر و خروجی‌ها
│   ├── capture.py       # وب‌کم، تصویر، استخراج فریم از ویدیو
│   ├── pipeline.py      # خط لوله‌ی اصلی
│   ├── db.py            # لایه‌ی ذخیره‌سازی SQLite (رویدادها + فیلدهای کارت)
│   ├── stats.py         # نمای سازگار آمار روی دیتابیس
│   ├── auth.py          # احراز هویدگی داشبورد
│   ├── dashboard.py     # صفحات داشبورد و لاگین
│   └── api.py           # سرور FastAPI
├── scripts/
│   ├── mock_vllm.py         # سرور ماک vLLM برای تست بدون GPU
│   ├── inspect_db.py        # بازرسی دیتابیس (خلاصه / جست‌وجوی شماره ملی)
│   ├── test_db.py           # تست لایه‌ی دیتابیس
│   ├── test_db_e2e.py       # تست end-to-end خط لوله→دیتابیس→API
│   └── get_vazirmatn.ps1    # دانلود فونت وزیرمتن
└── data/
    ├── images/          # همه‌ی تصاویر ورودی اینجا ذخیره می‌شوند
    ├── outputs/         # خروجی هر تصویر: <نام-تصویر>.json
    ├── app.db           # دیتابیس SQLite (منبع اصلی داده‌ها)
    └── stats/           # records.jsonl (فقط برای مهاجرت یک‌باره؛ بعدش بایگانی است)
```

## نصب

```bash
cd national_id_ocr
python -m venv .venv
.venv\Scripts\activate        # ویندوز  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env        # سپس آدرس و مدل vLLM خود را تنظیم کنید
```

نمونه‌ی `.env`:

```
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
```

## استفاده از CLI

```bash
# وب‌کم (یک فریم خودکار)
python cli.py --webcam

# وب‌کم با پنجره زنده؛ با Space فریم بگیرید، با q خارج شوید
python cli.py --webcam --interactive

# فایل تصویر
python cli.py --image "D:\my projects\test\id-card-rotated.jpg"

# ویدیو: همه‌ی فریم‌ها، یا هر ۲ ثانیه یک فریم
python cli.py --video card.mp4
python cli.py --video card.mp4 --every 2 --max-frames 10
```

## استفاده به‌صورت API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8080
```

سپس:

```bash
# آپلود فایل
curl -F "file=@card.jpg" http://localhost:8080/extract

#base64
curl -X POST http://localhost:8080/extract/base64 ^
  -H "Content-Type: application/json" ^
  -d "{\"image_base64\": \"<base64>\"}"

# ویدیو (هر ۱ ثانیه یک فریم؛ با every_seconds و max_frames قابل تنظیم)
curl -F "file=@clip.mp4" "http://localhost:8080/extract/video?every_seconds=1&max_frames=10"

# فهرست و خواندن خروجی‌ها
curl http://localhost:8080/outputs
curl http://localhost:8080/outputs/card
```

پاسخ هر `/extract` شامل `image` (مسیر ذخیره‌شده)، `output` (مسیر JSON)،
`card` (همان JSON شش‌فیلدی) و `elapsed_ms` (زمان پردازش) است.

## داکر (API + داشبورد)

```bash
cd national_id_ocr
docker compose up --build -d     # ساخت و اجرا
docker compose logs -f           # لاگ‌ها
docker compose down              # توقف
```

سرویس روی پورت `8080` بالا می‌آید: `/extract`، `/extract/video`، `/extract/base64`
و داشبورد در `/dashboard`. مستندات زنده‌ی API: `http://localhost:8080/docs`

### داده‌ها بیرون از داکر می‌مانند

فولدر `./data` روی هاست به‌صورت volume به `/app/data` داخل کانتینر mount می‌شود:

```
./data/
├── images/    # فریم‌ها و تصاویر ورودی
├── outputs/   # JSON هر تصویر
├── inputs/    # ویدیوهای آپلودشده
└── app.db     # دیتابیس SQLite
```

با `docker compose down` یا حذف کانتینر، هیچ‌کدام از بین نمی‌روند.

### نکته‌ی مهم: آدرس vLLM از داخل کانتینر

اگر vLLM روی خودِ همین ماشین (بیرون از داکر) اجراست، `localhost` داخل کانتینر
به معنی خود کانتینر است؛ در `.env` استفاده کنید:

```
VLLM_BASE_URL=http://host.docker.internal:8005/v1
```

اگر vLLM روی سرور دیگری است، همان IP/LAN قبلی کار می‌کند.

### اگر PyPI بسته است

هر دو لایه‌ی شبکه‌ی build پیش‌فرض روی میرورهای داخلی IME هستند:

- **ایمیج پایه:** `dockerhub.ime.co.ir/library/python:3.12-slim-bookworm` (host-based)
  - ⚠️ در شبکه‌های مختلف ممکن است DNS مقدار پیش‌فرض را حل نکند (split-horizon).
    روی سرور مقصد `python3 scripts/probe_base_registry.py` را اجرا کنید تا
    registry host-based سالمِ همان شبکه پیدا شود، و در `.env` سرور بگذارید:
    `REGISTRY_PREFIX=<هاست-سالم>/`
    (همچنین `DEBIAN_MIRROR=` و `PIP_INDEX_URL=` در صورت لزوم.)
  - build-arg ‏`REGISTRY_PREFIX`؛ جایگزین تست‌شده: `registry.ime.co.ir/`.
    در شبکه‌ی باز خالی کنید.
  - ⚠️ مسیرهای path-mounted ‏Nexus مثل `repo.ime.co.ir/repository/<name>/...`
    با `FROM` داکر کار **نمی‌کنند** (خطای `not found`) چون داکر `/v2/` را مستقیم
    بعد از host می‌گذارد؛ فقط endpoint ‏host-based مجاز است.
  - directive ‏`#syntax` عمداً حذف شده تا BuildKit برای frontend سراغ docker.io نرود
    (منبع تایم‌اوت‌های `registry-1.docker.io`).
- **APT (داخل ایمیج دبیان):** `https://linux.repo.ime.co.ir/repository/debian`
  (build-arg ‏`DEBIAN_MIRROR`)
- **pip:** `https://pypi.repo.ime.co.ir/repository/pypi-group/simple/`
  (build-argهای ‏`PIP_INDEX_URL` و `PIP_TRUSTED_HOST`)

علاوه بر آن، در `%APPDATA%\pip\pip.ini` و `registry-mirrors` داکر
(`https://dockerhub.ime.co.ir`) روی این ماشین پیکربندی و تست شده است.
نکته: اولین درخواست از آینه‌ی PyPI ممکن است ~۴۰ ثانیه طول بکشد
(Nexus در حال گرم‌کردن کش است)؛ `timeout=120` در pip.ini برای همین است.
اگر build قبلی روی pull ‏docker.io گیر کرده، Ctrl+C بزنید و دوباره build کنید.

## امنیت

کنترل‌های پیاده‌سازی‌شده (همه با `scripts/test_security.py` تست شده‌اند):

| موضوع | کنترل |
|---|---|
| احراز هویت API | `API_KEY` در `.env` → هدر `X-API-key` یا نشست داشبورد روی `/extract*` و `/outputs*` |
| Path traversal | `/outputs/{name}` فقط basename مجاز؛ resolve و بررسی داخل پوشه‌ی خروجی |
| DoS آپلود | خواندن استریمی با سقف `MAX_UPLOAD_IMAGE_MB` / `MAX_UPLOAD_VIDEO_MB` (پاسخ 413) |
| Brute-force لاگین | قفل موقت به‌ازای IP پس از `LOGIN_MAX_FAILURES` شکست (پاسخ 429 + Retry-After) |
| هدرهای امنیتی | CSP، `X-Frame-Options: DENY`، `nosniff`، `Referrer-Policy` روی همه‌ی پاسخ‌ها |
| کوکی نشست | `HttpOnly` + `SameSite=Lax`؛ با `SECURE_COOKIES=1` فقط روی TLS |
| XSS داشبورد | همه‌ی مقادیر پویا در سمت کلاینت escape می‌شوند |
| خروجی مدل (LLM05) | خروجی vLLM فقط به‌صورت JSON با اسکیما ثابت نرمال/اعتبارسنجی می‌شود؛ هرگز در SQL/shell/HTML خام استفاده نمی‌شود |
| SQL | همه‌ی کوئری‌ها parameterized (SQLite) |
| ایمیج داکر | کاربر non-root (`appuser`)، `.env` و `data/` خارج از ایمیج |
| وابستگی‌ها | نسخه‌ها در `requirements-docker.txt` pin شده‌اند (build تکرورپذیر) |
| `/health` | حداقلی (`{"status":"ok"}`) تا topology داخلی لو نرود |

### ریسک‌های باقی‌مانده / توصیه‌ها

- **PII در حالت سکون رمزنگاری نشده** (`app.db`، خروجی‌های JSON): روی دیسک سرور،
  دسترسی فایل‌سیستم را محدود کنید یا رمزنگاری volume را فعال کنید.
- **TLS ندارد**: برای deployment واقعی پشت reverse proxy با TLS اجرا کنید و
  `SECURE_COOKIES=1` بگذارید.
- **اسکن وابستگی‌ها**: به‌دلیل بسته بودن PyPI در این محیط انجام نشد؛ وقتی شبکه
  باز بود `pip-audit` یا `safety` را اجرا کنید.
- **قفل لاگین درون‌پروسسی است**: برای چند instance، آن را به Redis/DB منتقل کنید.
- **CORS پیش‌فرض خاموش است** (درست برای ابزار داخلی): اگر مرورگرِ دیگری لازم شد،
  فقط originهای مورد تأیید را whitelist کنید.
- `SECRET_KEY` پیش‌فرض تصادفی و موقتی است؛ مقدار ثابت و بلند در `.env` بگذارید.

تست امنیتی: `python scripts/test_security.py`

## داشبورد گزارش

همان سرور یک داشبورد وب با لاگین هم دارد:

```
http://localhost:8080/dashboard
```

- ورود با `DASHBOARD_USERNAME` / `DASHBOARD_PASSWORD` (فایل `.env`).
- هر پردازش (چه از CLI چه API) به‌صورت خودکار در `data/stats/records.jsonl`
  ثبت می‌شود: زمان، نام تصویر، موفق/ناموفق و **مدت زمان پری‌دیکشن**.
- داشبورد نمایش می‌دهد: تعداد کل پردازش‌ها، موفق/ناموفق، پردازش‌های امروز،
  میانگین/کمینه/بیشینه‌ی زمان، نمودار زمان تصویرهای اخیر و جدول رویدادها
  (بها‌سازی خودکار هر ۵ ثانیه).
- برای امنیت: `SECRET_KEY` و رمز قوی را در `.env` تنظیم کنید؛ نشست ۸ ساعت
  اعتبار دارد و cookie آن `HttpOnly` است.

## تضمین فرمت خروجی

- پرامپت دقیقاً همان متن درخواستی است (`src/prompt.py`) و از
  `response_format={"type": "json_object"}` استفاده می‌شود.
- خروجی مدل قبل از ذخیره پارس و **نرمال‌سازی** می‌شود
  (`src/schema.py`): کلیدهای اضافه حذف، فیلدهای گم‌شده `""`
  می‌شوند و ترتیب کلیدها همیشه همان شش فیلد تعریف‌شده است.
- کامای اضافه، کامنت و کوتهای هوشمند رایج خروجی مدل به‌صورت
  خودکار ترمیم می‌شوند و در صورت شکست، چند بار تلاش مجدد انجام
  می‌شود (`MAX_RETRIES`).

## دیتابیس (SQLite)

همه‌ی رویدادهای پردازش **به‌همراه فیلدهای استخراج‌شده‌ی کارت** در دیتابیس
SQLite ذخیره می‌شوند: `data/app.db` (بدون وابستگی خارجی، کتابخانه‌ی استاندارد).

هر رکورد شامل: زمان، نام/مسیر تصویر، مسیر JSON خروجی، وضعیت (موفق/ناموفق)،
زمان پری‌دیکشن (ms)، پیام خطا، نام مدل، و شش فیلد کارت
(نام، نام خانوادگی، نام پدر، شماره ملی، تاریخ تولد، پایان اعتبار).

- **مهاجرت خودکار:** اگر فایل قدیمی `data/stats/records.jsonl` وجود داشته باشد،
  در اولین اجرا یک‌بار به دیتابیس منتقل می‌شود (رکورد تکراری ساخته نمی‌شود).
- **بازرسی:** `python scripts/inspect_db.py` — خلاصه و ۲۰ رکورد اخیر؛
  `python scripts/inspect_db.py 0073351271` — جست‌وجو با شماره ملی.
- **تغییر مسیر دیتابیس:** متغیر محیطی `DATABASE_PATH` (پیش‌فرض `data/app.db`).
- **تست:** `python scripts/test_db.py` و `python scripts/test_db_e2e.py`.

## فونت داشبورد — وزیرمتن

داشبورد فونت **وزیرمتن** ([rastikerdar/vazirmatn](https://github.com/rastikerdar/vazirmatn)،
مجوز OFL 1.1) را با `@font-face` محلی سرو می‌کند. فایل‌های woff2 را در
`src/static/fonts/` قرار دهید:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\get_vazirmatn.ps1   # تلاش خودکار روی چند آینه
```

اگر دانلود ممکن نبود، از مرورگر woff2 را (Regular / Medium / SemiBold)
از [فولدر webfonts مخزن](https://github.com/rastikerdar/vazirmatn/tree/master/fonts/webfonts)
دانلود و در همان مسیر بگذارید. تا آن زمان داشبورد بی‌صدا به Tahoma برمی‌گردد.

تست اتصال: `python scripts\test_font_wiring.py`

## کاملاً آفلاین / لوکال

داشبورد و API هیچ ارجاعی به اینترنت ندارند و همه‌چیز لوکال سرو می‌شود:

- CSS/JS/Favicon: inline در HTML (favicon هم data URI است — بدون request به `/favicon.ico`)
- فونت وزیرمتن: از `src/static/fonts/` روی خودسرور (اگر فایل نباشد، fallback سیستمی Tahoma — همچنان آفلاین)
- آمار و داده‌ها: از SQLite محلی (`data/app.db`) با fetch نسبی
- CSP فقط `'self'` را مجاز می‌داند؛ هیچ CDN/font خارجی اجازه‌ی لود ندارد

راستی‌آزمایی: `python scripts/test_offline.py` — هر ارجاع خارجی (href/src/url()/@import/CDN)
را در صفحات رندر‌شده شکار می‌کند و پاسخ ۲۰۰ همه‌ی assetهای محلی را چک می‌کند.

## نکته

برای اینکه vLLM بتواند تصویر بخواند، مدل سرو‌شده باید
vision-language باشد (مثل `Qwen/Qwen2.5-VL` یا `InternVL`).