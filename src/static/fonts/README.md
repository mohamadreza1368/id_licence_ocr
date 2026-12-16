# وزیرمتن (Vazirmatn) — https://github.com/rastikerdar/vazirmatn

فونت‌های webfont باید اینجا قرار بگیرند تا داشبورد از وزیرمتن استفاده کند:

```
src/static/fonts/
├── Vazirmatn-Regular.woff2    (وزن 400)
├── Vazirmatn-Medium.woff2     (وزن 500)
└── Vazirmatn-SemiBold.woff2   (وزن 600)
```

## روش ۱ — اسکریپت دانلود (تلاش خودکار روی چندین آینه)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\get_vazirmatn.ps1
```

## روش ۲ — دانلود دستی

از یکی از این منابع woff2 را دانلود و در همین فولدر بگذارید:

- مخزن: `https://github.com/rastikerdar/vazirmatn/tree/master/fonts/webfonts`
- jsDelivr: `https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/fonts/webfonts/`
- صفحه‌ی فونت: `https://rastikerdar.github.io/vazirmatn/`

اگر فایلی موجود نباشد، داشبورد بی‌صدا به Tahoma برمی‌گردد و چیزی نمی‌شکند.

## مجوز

Vazirmatn با مجوز SIL Open Font License 1.1 منتشر شده و باندل محلی آن آزاد است.