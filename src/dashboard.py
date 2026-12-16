"""داشبورد وب: لاگین + گزارش آمار پردازش.

مسیرها (روی همان اپ FastAPI سوار می‌شوند):
    GET  /dashboard              صفحه‌ی لاگین یا داشبورد
    POST /dashboard/login        ورود با username/password
    GET  /dashboard/logout       خروج
    GET  /dashboard/api/stats    آمار (JSON، نیازمند نشست)

زبان طراحی UI: «کنسول اسکن» — تیره/صنعتی، تک‌رنگ‌له‌ی زمردی،
عدد‌ها مونواسپیس،Skeleton/empty/error states و احترام به reduced-motion.
"""
from __future__ import annotations

import threading
import time

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from . import auth, settings, stats

router = APIRouter(tags=["dashboard"])

# ضد brute-force: شمار شکست‌های لاگین به‌ازای هر IP (حافظه‌ای، درون‌پروسسی)
_failures: dict[str, list] = {}  # ip -> [count, locked_until_ts]
_failures_lock = threading.Lock()


def _login_locked(ip: str) -> tuple[bool, int]:
    with _failures_lock:
        rec = _failures.get(ip)
        if rec and rec[1] > time.time():
            return True, int(rec[1] - time.time())
    return False, 0


def _register_failure(ip: str) -> None:
    with _failures_lock:
        rec = _failures.get(ip) or [0, 0]
        rec[0] += 1
        if rec[0] >= settings.LOGIN_MAX_FAILURES:
            rec[1] = time.time() + settings.LOGIN_LOCKOUT_SECONDS
        _failures[ip] = rec


def _reset_failures(ip: str) -> None:
    with _failures_lock:
        _failures.pop(ip, None)

_CSS = """
/* وزیرمتن — OFL 1.1؛ فایل‌ها داخل src/static/fonts باندل شده‌اند.
   اگر فایلی موجود نباشد، مرورگر بی‌صدا به Tahoma برمی‌گردد. */
@font-face{font-family:'Vazirmatn';src:url('/static/fonts/Vazirmatn-Regular.woff2') format('woff2');
  font-weight:400;font-style:normal;font-display:swap}
@font-face{font-family:'Vazirmatn';src:url('/static/fonts/Vazirmatn-Medium.woff2') format('woff2');
  font-weight:500;font-style:normal;font-display:swap}
@font-face{font-family:'Vazirmatn';src:url('/static/fonts/Vazirmatn-SemiBold.woff2') format('woff2');
  font-weight:600;font-style:normal;font-display:swap}
:root{
  --bg:#0e1211;            /* زغال‌سنگ با ته‌رنگ سبز — نه سیاه خالص */
  --surface:#151a19;
  --surface-2:#1a211f;
  --line:#263029;          /* موهای رابط (hairline) */
  --line-strong:#33403a;
  --text:#e6ede9;
  --muted:#8aa096;
  --accent:#3ecf8e;        /* تنها رنگ لهجه — زمردی کم‌اشباع */
  --accent-dim:rgba(62,207,142,.13);
  --danger:#ef8354;
  --danger-dim:rgba(239,131,84,.13);
  --mono:"JetBrains Mono","Cascadia Mono",Consolas,"Courier New",monospace;
  --sans:'Vazirmatn',Vazirmatn,Tahoma,"Segoe UI",sans-serif;
  --r-lg:14px; --r-md:10px;
}
*{box-sizing:border-box;margin:0;padding:0}
html{color-scheme:dark}
body{
  font-family:var(--sans);background:var(--bg);color:var(--text);
  direction:rtl;min-height:100dvh;font-size:15px;line-height:1.7;
}
/* بافت گرین ثابت و بدون اثر روی تعامل */
body::after{
  content:"";position:fixed;inset:0;z-index:99;pointer-events:none;opacity:.05;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='120' height='120' filter='url(%23n)' opacity='.6'/%3E%3C/svg%3E");
}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
button{font-family:inherit;cursor:pointer}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:4px}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums;direction:ltr;unicode-bidi:isolate}

/* ---------- هدر ---------- */
.topbar{
  display:flex;justify-content:space-between;align-items:center;gap:12px;
  padding:14px 24px;background:var(--surface);border-bottom:1px solid var(--line);
  position:sticky;top:0;z-index:10;
}
.brand{display:flex;align-items:center;gap:12px;min-width:0}
.led{width:9px;height:9px;border-radius:50%;background:var(--accent);flex-shrink:0;
  box-shadow:0 0 0 0 var(--accent-dim);animation:pulse 2.4s ease-out infinite}
@keyframes pulse{
  0%{box-shadow:0 0 0 0 rgba(62,207,142,.45)}
  70%{box-shadow:0 0 0 9px rgba(62,207,142,0)}
  100%{box-shadow:0 0 0 0 rgba(62,207,142,0)}
}
.brand h1{font-size:16px;font-weight:600;letter-spacing:-.01em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.brand .sub{font-family:var(--mono);font-size:11px;color:var(--muted);direction:ltr;unicode-bidi:isolate}
.topbar .actions{display:flex;align-items:center;gap:14px}
.sync{font-family:var(--mono);font-size:11px;color:var(--muted);direction:ltr;unicode-bidi:isolate}
.logout{
  font-size:13px;color:var(--muted);padding:6px 12px;border:1px solid var(--line-strong);
  border-radius:var(--r-md);transition:color .2s,border-color .2s,background .2s;
}
.logout:hover{color:var(--text);border-color:var(--accent);background:var(--accent-dim);text-decoration:none}
.logout:active{transform:translateY(1px)}

/* ---------- چیدمان ---------- */
main{max-width:1200px;margin:0 auto;padding:28px 24px 56px}
.section-title{
  display:flex;align-items:baseline;gap:10px;margin:34px 0 14px;
  font-size:14px;font-weight:600;color:var(--text);
}
.section-title::before{content:"";width:18px;height:2px;background:var(--accent);border-radius:1px}
.section-title .hint{font-size:12px;font-weight:400;color:var(--muted)}

/* Bento نامتقارن: کاشی بزرگ + کاشی‌های ریز با خطوط مو */
.bento{display:grid;grid-template-columns:1.6fr 1fr 1fr 1fr;gap:1px;
  background:var(--line);border:1px solid var(--line);border-radius:var(--r-lg);overflow:hidden}
.tile{background:var(--surface);padding:20px 22px;display:flex;flex-direction:column;gap:6px;
  animation:rise .5s cubic-bezier(.2,.7,.3,1) both;animation-delay:calc(var(--i,0)*70ms)}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.tile .label{font-size:12px;color:var(--muted)}
.tile .value{font-family:var(--mono);font-variant-numeric:tabular-nums;direction:ltr;unicode-bidi:isolate;
  font-size:30px;font-weight:600;line-height:1.15}
.tile .value small{font-size:13px;font-weight:400;color:var(--muted);margin-inline-start:4px}
.tile.hero{grid-row:span 2;flex-direction:row;align-items:center;gap:22px}
.tile.hero .value{font-size:44px}
.tile .foot{font-size:12px;color:var(--muted)}
.tile .foot b{color:var(--text);font-weight:500}
.ok-color{color:var(--accent)} .bad-color{color:var(--danger)}

/* دونات نرخ موفقیت */
.donut{position:relative;width:118px;height:118px;flex-shrink:0}
.donut svg{transform:rotate(-90deg)}
.donut .track{fill:none;stroke:var(--line-strong);stroke-width:9}
.donut .ring{fill:none;stroke:var(--accent);stroke-width:9;stroke-linecap:round;
  transition:stroke-dasharray .8s cubic-bezier(.2,.7,.3,1)}
.donut .center{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.donut .center .pct{font-family:var(--mono);font-size:22px;font-weight:600;direction:ltr}
.donut .center .cap{font-size:10px;color:var(--muted)}

/* ---------- نمودار میله‌ای ---------- */
.panel{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-lg);padding:8px 0}
.chart-row{display:grid;grid-template-columns:minmax(0,1fr) 200px 84px;gap:14px;align-items:center;
  padding:9px 20px;border-bottom:1px solid var(--line)}
.chart-row:last-child{border-bottom:none}
.bar-track{height:7px;background:var(--surface-2);border-radius:4px;overflow:hidden}
.bar-fill{height:100%;width:var(--w,0%);background:var(--accent);border-radius:4px}
.bar-fill.fail{background:var(--danger)}
/* انیمیشن ورودی فقط برای رندر اول (کلاس .animate موقتاً اضافه می‌شود) */
.panel.animate .bar-fill{transform-origin:right center;
  animation:grow .6s cubic-bezier(.2,.7,.3,1) both;animation-delay:calc(var(--i,0)*45ms)}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
.chart-row .name{font-size:12px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  direction:ltr;unicode-bidi:isolate;text-align:left}
.chart-row .ms{font-family:var(--mono);font-size:12px;color:var(--text);direction:ltr;unicode-bidi:isolate;text-align:left}

/* ---------- جدول ---------- */
.table-wrap{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-lg);overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px;min-width:640px}
th{font-size:11px;font-weight:500;color:var(--muted);text-align:right;padding:11px 16px;
  border-bottom:1px solid var(--line-strong);white-space:nowrap;
  position:sticky;top:0;background:var(--surface)}
td{padding:10px 16px;border-bottom:1px solid var(--line);vertical-align:middle}
tbody tr{transition:background .15s}
tbody tr:hover{background:var(--surface-2)}
tbody tr:last-child td{border-bottom:none}
td.mono{font-family:var(--mono);font-size:12px;direction:ltr;unicode-bidi:isolate}
td .img{direction:ltr;unicode-bidi:isolate;display:block;max-width:280px;overflow:hidden;
  text-overflow:ellipsis;white-space:nowrap;font-size:12px;color:var(--muted)}
.badge{display:inline-flex;align-items:center;gap:6px;padding:2px 10px;border-radius:6px;font-size:11px}
.badge::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.badge.ok{background:var(--accent-dim);color:var(--accent)}
.badge.bad{background:var(--danger-dim);color:var(--danger)}
td .err{font-size:11px;color:var(--muted);max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:block}

/* ---------- حالت‌ها: skeleton / empty / error ---------- */
.skeleton{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-lg);
  padding:22px;margin-bottom:14px;position:relative;overflow:hidden}
.skeleton::after{content:"";position:absolute;inset:0;
  background:linear-gradient(90deg,transparent,rgba(230,237,233,.05),transparent);
  animation:shimmer 1.4s infinite;transform:translateX(100%)}
@keyframes shimmer{to{transform:translateX(-100%)}}
.skeleton .line{height:12px;border-radius:4px;background:var(--surface-2);margin-bottom:10px}
.skeleton .line.w60{width:60%} .skeleton .line.w40{width:40%}
.empty{padding:44px 24px;text-align:center;color:var(--muted)}
.empty .glyph{width:44px;height:44px;margin:0 auto 12px;border:1px dashed var(--line-strong);
  border-radius:10px;display:flex;align-items:center;justify-content:center;color:var(--line-strong)}
.empty b{display:block;color:var(--text);font-weight:500;margin-bottom:4px}
.empty p{font-size:13px}
.neterr{display:none;margin-bottom:16px;padding:10px 16px;border:1px solid var(--danger);
  border-radius:var(--r-md);background:var(--danger-dim);color:var(--danger);font-size:13px}
.neterr.show{display:block}
.footnote{margin-top:18px;font-size:12px;color:var(--muted)}
.footnote .num{color:var(--text)}

/* ---------- ریسپانسیو ---------- */
@media (max-width:900px){
  .bento{grid-template-columns:1fr 1fr}
  .tile.hero{grid-row:auto;grid-column:span 2}
}
@media (max-width:600px){
  .bento{grid-template-columns:1fr}
  .tile.hero{grid-column:span 1;flex-direction:column;align-items:flex-start}
  .chart-row{grid-template-columns:minmax(0,1fr) 70px}
  .chart-row .name{display:none}
  main{padding:20px 14px 48px}
}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none!important;transition:none!important}
}
"""

_LOGIN_CSS = _CSS + """
/* صفحه‌ی ورود */
.login-wrap{min-height:100dvh;display:flex;align-items:center;justify-content:center;padding:24px}
.login-card{width:min(380px,100%);background:var(--surface);border:1px solid var(--line);
  border-radius:var(--r-lg);padding:34px 30px;animation:rise .5s cubic-bezier(.2,.7,.3,1) both}
.login-card .head{display:flex;align-items:center;gap:10px;margin-bottom:6px}
.login-card h1{font-size:17px;font-weight:600}
.login-card .sub{font-family:var(--mono);font-size:11px;color:var(--muted);margin-bottom:26px;
  direction:ltr;unicode-bidi:isolate}
.field{margin-bottom:16px}
.field label{display:block;font-size:12px;color:var(--muted);margin-bottom:6px}
.field input{
  width:100%;padding:11px 13px;border-radius:var(--r-md);border:1px solid var(--line-strong);
  background:var(--bg);color:var(--text);font-family:inherit;font-size:15px;
  transition:border-color .2s,background .2s;
}
.field input:hover{border-color:var(--muted)}
.field input:focus{outline:none;border-color:var(--accent);background:var(--surface)}
.login-btn{
  width:100%;margin-top:6px;padding:12px;border:none;border-radius:var(--r-md);
  background:var(--accent);color:#08110c;font-size:15px;font-weight:600;
  transition:filter .2s,transform .1s;
}
.login-btn:hover{filter:brightness(1.08)}
.login-btn:active{transform:translateY(1px)}
.login-err{display:flex;align-items:center;gap:8px;margin-bottom:16px;padding:9px 13px;
  border:1px solid var(--danger);border-radius:var(--r-md);background:var(--danger-dim);
  color:var(--danger);font-size:13px}
.login-err[hidden]{display:none}
"""

_SVG_LOGO = """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#3ecf8e"
 stroke-width="1.6" stroke-linecap="round" aria-hidden="true">
 <rect x="3" y="5" width="18" height="14" rx="2.5"/>
 <circle cx="8.5" cy="11" r="2"/><path d="M5.5 16.2c.6-1.6 1.7-2.4 3-2.4s2.4.8 3 2.4"/>
 <path d="M14.5 9.5h4M14.5 12.5h4M14.5 15.5h2.5"/></svg>"""

# favicon کاملاً لوکال (data URI) — بدون هیچ request خارجی یا 404 روی /favicon.ico
_FAVICON = (
    "data:image/svg+xml,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>"
    "<rect x='3' y='5' width='18' height='14' rx='2.5' fill='none' stroke='%233ecf8e' stroke-width='1.6'/>"
    "<circle cx='8.5' cy='11' r='2' fill='%233ecf8e'/>"
    "<path d='M5.5 16.2c.6-1.6 1.7-2.4 3-2.4s2.4.8 3 2.4M14.5 9.5h4M14.5 12.5h4' "
    "stroke='%233ecf8e' stroke-width='1.6' fill='none' stroke-linecap='round'/></svg>"
)

LOGIN_HTML = """<!DOCTYPE html><html lang="fa" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="ورود به کنسول پایش استخراج کارت ملی">
<link rel="icon" href="__FAVICON__">
<title>ورود — کنسول OCR کارت ملی</title><style>__CSS__</style></head>
<body><div class="login-wrap"><form class="login-card" method="post" action="/dashboard/login">
<div class="head">__LOGO__<h1>کنسول OCR کارت ملی</h1></div>
<div class="sub">national-id · vLLM pipeline</div>
<div class="login-err" role="alert" __ERR_ATTR__>__ERR_ICON__<span>__ERROR__</span></div>
<div class="field"><label for="username">نام کاربری</label>
<input id="username" name="username" autocomplete="username" required></div>
<div class="field"><label for="password">رمز عبور</label>
<input id="password" name="password" type="password" autocomplete="current-password" required></div>
<button class="login-btn" type="submit">ورود به کنسول</button>
</form></div></body></html>"""

DASHBOARD_HTML = """<!DOCTYPE html><html lang="fa" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="داشبورد پایش پردازش کارت ملی">
<link rel="icon" href="__FAVICON__">
<title>کنسول OCR کارت ملی</title><style>__CSS__</style></head>
<body>
<header class="topbar">
  <div class="brand">__LOGO__
    <div><h1>کنسول OCR کارت ملی</h1><span class="sub">pipeline · vLLM</span></div>
  </div>
  <div class="actions">
    <span class="sync" id="sync" role="status">در حال همگام‌سازی…</span>
    <a class="logout" href="/dashboard/logout">خروج</a>
  </div>
</header>
<main>
  <div class="neterr" id="neterr" role="alert">ارتباط با سرور برقرار نشد؛ تلاش خودکار ادامه دارد.</div>

  <div id="loading">
    <div class="skeleton"><div class="line w40"></div><div class="line w60"></div><div class="line w40"></div></div>
    <div class="skeleton"><div class="line w60"></div><div class="line w40"></div></div>
  </div>

  <div id="content" hidden>
    <section class="bento" aria-label="آمار کلی">
      <div class="tile hero" style="--i:0">
        <div class="donut" aria-hidden="true">
          <svg width="118" height="118" viewBox="0 0 118 118">
            <circle class="track" cx="59" cy="59" r="50"/>
            <circle class="ring" id="ring" cx="59" cy="59" r="50" stroke-dasharray="0 314.16"/>
          </svg>
          <div class="center"><span class="pct" id="rate">—</span><span class="cap">نرخ موفقیت</span></div>
        </div>
        <div>
          <div class="label">کل پردازش‌ها</div>
          <div class="value" id="s-total">—</div>
          <div class="foot">آخرین اجرا: <b class="num" id="s-last">—</b></div>
          <div class="foot">امروز: <b class="num" id="s-today">—</b> پردازش</div>
        </div>
      </div>
      <div class="tile" style="--i:1"><div class="label">موفق</div>
        <div class="value ok-color" id="s-success">—</div></div>
      <div class="tile" style="--i:2"><div class="label">ناموفق</div>
        <div class="value bad-color" id="s-failed">—</div></div>
      <div class="tile" style="--i:3"><div class="label">میانگین پری‌دیکشن</div>
        <div class="value" id="s-avg">—<small>ms</small></div>
        <div class="foot">کمینه/بیشینه: <b class="num" id="s-minmax">—</b></div></div>
    </section>

    <h2 class="section-title">زمان پری‌دیکشن تصویرهای اخیر <span class="hint">۱۲ رویداد آخر</span></h2>
    <div class="panel" id="chart-panel" aria-label="نمودار زمان پردازش">
      <div class="chart-row"><div class="bar-track"><div class="bar-fill" style="--w:0%"></div></div>
        <div class="name">—</div><div class="ms">—</div></div>
    </div>
    <div class="empty" id="chart-empty" hidden>
      <div class="glyph"><svg width="20" height="20" viewBox="0 0 24 24" fill="none"
        stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true">
        <path d="M4 19V9M10 19V5M16 19v-8M22 19H2"/></svg></div>
      <b>هنوز پردازشی ثبت نشده</b>
      <p>اولین تصویر را از CLI یا API بفرستید؛ زمان پری‌دیکشن اینجا نمودار می‌شود.</p>
    </div>

    <h2 class="section-title">رویدادها <span class="hint">۳۰ مورد آخر</span></h2>
    <div class="table-wrap" id="table-wrap">
      <table>
        <thead><tr><th>زمان</th><th>تصویر</th><th>وضعیت</th><th>مدت</th><th>خطا</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
    </div>
    <div class="empty" id="rows-empty" hidden>
      <div class="glyph"><svg width="20" height="20" viewBox="0 0 24 24" fill="none"
        stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true">
        <rect x="4" y="4" width="16" height="16" rx="3"/><path d="M8 10h8M8 14h5"/></svg></div>
      <b>جدولی وجود ندارد</b>
      <p>رویدادهای پردازش به‌صورت خودکار اینجا فهرست می‌شوند.</p>
    </div>

    <p class="footnote">بها‌سازی هر ۱۵ ثانیه و تنها وقتی این تب فعال است · داده‌ها از <span class="num">data/stats/records.jsonl</span></p>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fa = n => Number(n).toLocaleString('fa-IR');
const C = 2 * Math.PI * 50;
const REFRESH_MS = 15000;

let lastPayload = null;   // برای پرش از رندر وقتی داده‌ای عوض نشده
let firstRender = true;

function renderStats(data){
  const pct = data.total ? Math.round(data.success / data.total * 100) : 0;
  const rateText = data.total ? fa(pct) + '٪' : '—';
  if($('rate').textContent !== rateText){
    $('ring').setAttribute('stroke-dasharray', `${(pct/100*C).toFixed(1)} ${C.toFixed(1)}`);
    $('rate').textContent = rateText;
  }
  $('s-total').textContent = fa(data.total);
  $('s-success').textContent = fa(data.success);
  $('s-failed').textContent = fa(data.failed);
  $('s-today').textContent = fa(data.today);
  $('s-avg').innerHTML = (data.avg_ms != null ? fa(Math.round(data.avg_ms)) : '—') + '<small>ms</small>';
  $('s-minmax').textContent = data.min_ms != null
    ? `${fa(Math.round(data.min_ms))} / ${fa(Math.round(data.max_ms))}` : '—';
  $('s-last').textContent = data.last_run ? data.last_run.replace('T',' ') : '—';
}

function renderChart(rec){
  const chart = rec.slice(0, 12);
  const maxMs = Math.max(1, ...chart.map(r => r.elapsed_ms || 0));
  $('chart-panel').innerHTML = chart.map((r, i) => `
    <div class="chart-row">
      <div class="bar-track"><div class="bar-fill ${r.status === 'success' ? '' : 'fail'}"
        style="--w:${Math.round((r.elapsed_ms || 0) / maxMs * 100)}%;--i:${i}"></div></div>
      <div class="name" title="${esc(r.image)}">${esc(r.image)}</div>
      <div class="ms">${r.elapsed_ms != null ? fa(Math.round(r.elapsed_ms)) + ' ms' : '—'}</div>
    </div>`).join('');
}

function renderTable(rec){
  $('rows').innerHTML = rec.slice(0, 30).map(r => `
    <tr>
      <td class="mono">${esc((r.ts || '').replace('T', ' '))}</td>
      <td><span class="img" title="${esc(r.image)}">${esc(r.image)}</span></td>
      <td><span class="badge ${r.status === 'success' ? 'ok' : 'bad'}">${r.status === 'success' ? 'موفق' : 'ناموفق'}</span></td>
      <td class="mono">${r.elapsed_ms != null ? fa(Math.round(r.elapsed_ms)) : '—'}</td>
      <td><span class="err" title="${esc(r.error || '')}">${esc(r.error || '')}</span></td>
    </tr>`).join('');
}

async function refresh(){
  let data;
  try{
    const r = await fetch('/dashboard/api/stats');
    if(r.status === 401){ location.reload(); return; }
    data = await r.json();
    $('neterr').classList.remove('show');
  }catch(e){
    $('neterr').classList.add('show');
    return;
  }

  $('sync').textContent = 'synced ' + new Date().toLocaleTimeString('en-GB');

  // اگر داده‌ای تغییر نکرده، هیچ‌چیز رندر نشود (بدون چشمک)
  const payload = JSON.stringify(data);
  if(!firstRender && payload === lastPayload) return;
  lastPayload = payload;

  renderStats(data);

  const rec = data.recent || [];
  const hasData = data.total > 0;
  $('chart-empty').hidden = hasData;
  $('rows-empty').hidden = hasData;
  $('chart-panel').style.display = hasData ? '' : 'none';
  $('table-wrap').style.display = hasData ? '' : 'none';

  if(hasData){
    renderChart(rec);
    renderTable(rec);
  }

  if(firstRender){
    firstRender = false;
    $('loading').hidden = true;
    $('content').hidden = false;
    // انیمیشن ورودی فقط یک بار؛ بعد از اتمام کلاس برداشته می‌شود
    const panel = $('chart-panel');
    panel.classList.add('animate');
    setTimeout(() => panel.classList.remove('animate'), 2500);
  }
}

// فقط وقتی تب فعال است رفرش شود؛ بازگشت تب = fetch فوری
function tick(){ if(!document.hidden) refresh(); }
refresh();
setInterval(tick, REFRESH_MS);
document.addEventListener('visibilitychange', () => { if(!document.hidden) refresh(); });
</script>
</body></html>"""

_ERR_ICON = """<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
 stroke-width="1.8" stroke-linecap="round" aria-hidden="true">
 <circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.4v.1"/></svg>"""


def _login_page(error: str = "") -> str:
    page = _LOGIN_CSS.replace("__CSS__", "")
    html = (
        LOGIN_HTML.replace("__CSS__", page)
        .replace("__LOGO__", _SVG_LOGO)
        .replace("__FAVICON__", _FAVICON)
    )
    if error:
        html = html.replace("__ERR_ATTR__", "").replace("__ERROR__", error)
    else:
        html = html.replace("__ERR_ATTR__", "hidden").replace("__ERR_ICON__", "").replace("__ERROR__", "")
    html = html.replace("__ERR_ICON__", _ERR_ICON) if error else html
    return html


def _session_user(request: Request) -> str | None:
    data = auth.verify_session(request.cookies.get(auth.SESSION_COOKIE))
    return data.get("user") if data else None


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    if _session_user(request):
        return HTMLResponse(
            DASHBOARD_HTML.replace("__CSS__", _CSS)
            .replace("__LOGO__", _SVG_LOGO)
            .replace("__FAVICON__", _FAVICON)
        )
    return HTMLResponse(_login_page())


@router.post("/dashboard/login", response_model=None)
async def login(request: Request):
    ip = request.client.host if request.client else "unknown"
    locked, retry_after = _login_locked(ip)
    if locked:
        page = _login_page(
            f"تلاش‌های ناموفق زیاد بود؛ حدود {retry_after} ثانیه دیگر دوباره تلاش کنید."
        )
        return HTMLResponse(page, status_code=429, headers={"Retry-After": str(retry_after)})

    form = await request.form()
    username = str(form.get("username", ""))
    password = str(form.get("password", ""))

    if auth.check_credentials(username, password):
        _reset_failures(ip)
        response = RedirectResponse("/dashboard", status_code=303)
        response.set_cookie(
            auth.SESSION_COOKIE,
            auth.create_session(username),
            httponly=True,
            secure=settings.SECURE_COOKIES,
            samesite="lax",
            max_age=auth.SESSION_MAX_AGE_SECONDS,
        )
        return response

    _register_failure(ip)
    return HTMLResponse(_login_page("نام کاربری یا رمز عبور اشتباه است."), status_code=401)


@router.get("/dashboard/logout")
def logout() -> RedirectResponse:
    response = RedirectResponse("/dashboard", status_code=303)
    response.delete_cookie(auth.SESSION_COOKIE)
    return response


@router.get("/dashboard/api/stats")
def api_stats(request: Request) -> JSONResponse:
    if not _session_user(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    return JSONResponse(stats.summary())