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
├── run.py               # نقطه‌ی ورود اجرای سرور API و داشبورد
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
python3 -m venv .venv
source .venv/bin/activate     # لینوکس/مک  (ویندوز: .venv\Scripts\activate)
pip install -r requirements.txt
cp .env.example .env          # سپس آدرس و مدل vLLM خود را تنظیم کنید
```

اگر دسترسی مستقیم به PyPI محدود است، با آینه‌ی داخلی نصب کنید:

```bash
pip install --default-timeout=180 --retries=5 \
  -i https://pypi.repo.ime.co.ir/repository/pypi-group/simple/ \
  --trusted-host pypi.repo.ime.co.ir \
  -r requirements.txt
```

> روی سرور لینوکس بدون محیط گرافیکی، اگر هنگام `import cv2` خطای `libgthread-2.0.so.0` گرفتید، `libglib2.0-0` (یا در دبیان/اوبونتو جدید `libglib2.0-0t64`) را نصب کنید یا از `opencv-python-headless` استفاده کنید.

نمونه‌ی `.env`:

```
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
HOST=0.0.0.0
PORT=8080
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

## استفاده به‌صورت API و داشبورد

```bash
python run.py
# یا مستقیماً با uvicorn:
uvicorn src.api:app --host 0.0.0.0 --port 8080
```

سرویس روی پورت `8080` (قابل تنظیم با `HOST`/`PORT` در `.env`) بالا می‌آید:
- مستندات زنده‌ی API: `http://localhost:8080/docs`
- داشبورد گزارش: `http://localhost:8080/dashboard`

برای اجرا در پس‌زمینه روی سرور لینوکس:

```bash
nohup .venv/bin/python run.py > app.log 2>&1 &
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

### مسیر ذخیره‌ی داده‌ها

همه‌ی داده‌ها در پوشه‌ی `./data` (قابل تغییر با `DATA_DIR` در `.env`) نگه‌داری می‌شوند:

```
./data/
├── images/    # فریم‌ها و تصاویر ورودی
├── outputs/   # JSON هر تصویر
├── inputs/    # ویدیوهای آپلودشده
└── app.db     # دیتابیس SQLite
```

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