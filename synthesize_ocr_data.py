import os
import sys
import csv
import math
import random
import argparse
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import config
from tokenizer import CTCLabelConverter

# ==============================================================================
# Pure-Python Persian / Arabic Contextual Shaper (Fallback if arabic_reshaper /
# python-bidi are not installed)
# ==============================================================================
ARABIC_FORMS = {
    "\u0621": ("\uFE80", "", "", ""),                    # ء
    "\u0622": ("\uFE81", "\uFE82", "", ""),              # آ
    "\u0623": ("\uFE83", "\uFE84", "", ""),              # أ
    "\u0624": ("\uFE85", "\uFE86", "", ""),              # ؤ
    "\u0625": ("\uFE87", "\uFE88", "", ""),              # إ
    "\u0626": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"),  # ئ
    "\u0627": ("\uFE8D", "\uFE8E", "", ""),              # ا
    "\u0628": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"),  # ب
    "\u0629": ("\uFE93", "\uFE94", "", ""),              # ة
    "\u062A": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"),  # ت
    "\u062B": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"),  # ث
    "\u062C": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"),  # ج
    "\u062D": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"),  # ح
    "\u062E": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"),  # خ
    "\u062F": ("\uFEA9", "\uFEAA", "", ""),              # د
    "\u0630": ("\uFEAB", "\uFEAC", "", ""),              # ذ
    "\u0631": ("\uFEAD", "\uFEAE", "", ""),              # ر
    "\u0632": ("\uFEAF", "\uFEB0", "", ""),              # ز
    "\u0633": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"),  # س
    "\u0634": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"),  # ش
    "\u0635": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"),  # ص
    "\u0636": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"),  # ض
    "\u0637": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"),  # ط
    "\u0638": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"),  # ظ
    "\u0639": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"),  # ع
    "\u063A": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"),  # غ
    "\u0641": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"),  # ف
    "\u0642": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"),  # ق
    "\u0643": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"),  # ك
    "\u0644": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"),  # ل
    "\u0645": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"),  # م
    "\u0646": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"),  # ن
    "\u0647": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"),  # ه
    "\u0648": ("\uFEED", "\uFEEE", "", ""),              # و
    "\u0649": ("\uFEEF", "\uFEF0", "", ""),              # ى
    "\u064A": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"),  # ي
    # Persian letters
    "\u067E": ("\uFB56", "\uFB57", "\uFB58", "\uFB59"),  # پ
    "\u0686": ("\uFB7A", "\uFB7B", "\uFB7C", "\uFB7D"),  # چ
    "\u0698": ("\uFB8A", "\uFB8B", "", ""),              # ژ
    "\u06A9": ("\uFB8E", "\uFB8F", "\uFB90", "\uFB91"),  # ک
    "\u06AF": ("\uFB92", "\uFB93", "\uFB94", "\uFB95"),  # گ
    "\u06CC": ("\uFBFC", "\uFBFD", "\uFBFE", "\uFBFF"),  # ی
}

LAM_ALEF_LIGATURES = {
    "\u0622": ("\uFEF5", "\uFEF6"),  # لآ
    "\u0623": ("\uFEF7", "\uFEF8"),  # لأ
    "\u0625": ("\uFEF9", "\uFEFA"),  # لإ
    "\u0627": ("\uFEFB", "\uFEFC"),  # لا
}


def _can_connect_next(ch: str) -> bool:
    forms = ARABIC_FORMS.get(ch)
    return bool(forms and forms[2])


def _can_connect_prev(ch: str) -> bool:
    forms = ARABIC_FORMS.get(ch)
    return bool(forms and forms[1])


def _is_ltr_char(ch: str) -> bool:
    return (ch.isascii() and ch.isdigit()) or ch in "۰۱۲۳۴۵۶۷۸۹/-."


def _reshape_persian_pure(text: str) -> str:
    if not text:
        return text

    shaped_chars: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\u200c":  # ZWNJ breaks connection
            i += 1
            continue

        if ch == "\u0644" and i + 1 < n and text[i + 1] in LAM_ALEF_LIGATURES:
            prev_ch = text[i - 1] if i > 0 else ""
            connect_prev = _can_connect_next(prev_ch)
            iso, fin = LAM_ALEF_LIGATURES[text[i + 1]]
            shaped_chars.append(fin if connect_prev else iso)
            i += 2
            continue

        forms = ARABIC_FORMS.get(ch)
        if not forms:
            shaped_chars.append(ch)
            i += 1
            continue

        prev_ch = text[i - 1] if i > 0 else ""
        next_ch = text[i + 1] if i + 1 < n else ""

        connect_prev = _can_connect_next(prev_ch) and _can_connect_prev(ch)
        connect_next = _can_connect_next(ch) and _can_connect_prev(next_ch)

        if connect_prev and connect_next and forms[3]:
            shaped_chars.append(forms[3])
        elif connect_prev and forms[1]:
            shaped_chars.append(forms[1])
        elif connect_next and forms[2]:
            shaped_chars.append(forms[2])
        else:
            shaped_chars.append(forms[0])
        i += 1

    has_persian_letters = any(ch in ARABIC_FORMS for ch in text)
    if not has_persian_letters:
        return "".join(shaped_chars)

    runs: List[Tuple[bool, str]] = []
    curr: List[str] = []
    curr_is_ltr = None
    for ch in shaped_chars:
        is_ltr = _is_ltr_char(ch)
        if curr_is_ltr is None:
            curr_is_ltr = is_ltr
            curr.append(ch)
        elif is_ltr == curr_is_ltr or ch == " ":
            if ch == " " and curr_is_ltr:
                runs.append((True, "".join(curr)))
                curr = [ch]
                curr_is_ltr = False
            else:
                curr.append(ch)
        else:
            runs.append((curr_is_ltr, "".join(curr)))
            curr = [ch]
            curr_is_ltr = is_ltr
    if curr:
        runs.append((bool(curr_is_ltr), "".join(curr)))

    visual_parts = []
    for is_ltr, segment in reversed(runs):
        visual_parts.append(segment if is_ltr else segment[::-1])
    return "".join(visual_parts)


def make_text_renderer():
    """
    Selects the right Persian shaping/BiDi backend for the current platform:
      - If Pillow has native 'raqm' (HarfBuzz + FriBidi, common on Linux servers),
        DO NOT pre-reshape or reverse strings! Passing pre-reversed text into raqm
        causes double-BiDi reversal (e.g. 'محمد' -> 'دمحم').
      - Otherwise (e.g. Windows without libraqm), use arabic_reshaper + python-bidi
        if installed, or fall back to the built-in pure-Python shaper.
    """
    try:
        from PIL import features
        if features.check("raqm"):
            print("[*] Persian shaping backend: Pillow native libraqm (HarfBuzz + FriBidi) -> keeping logical order")
            return lambda text: text
    except Exception:
        pass

    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        reshaper = arabic_reshaper.ArabicReshaper(
            configuration={"delete_harakat": True, "support_ligatures": True}
        )

        def _render_lib(text: str) -> str:
            return get_display(reshaper.reshape(text))

        print("[*] Persian shaping backend: arabic_reshaper + python-bidi")
        return _render_lib
    except ImportError:
        print("[*] Persian shaping backend: built-in pure-Python shaper")
        return _reshape_persian_pure


# ==============================================================================
# Font Discovery (Prefer Sans-Serif Persian Fonts matching real ID cards)
# ==============================================================================
# Real Iranian smart national ID cards use a clean geometric sans-serif font
# (e.g. IRANSans, Vazirmatn, B Yekan, Yekan). We prioritize those if present,
# and avoid serif fonts like Times New Roman.
PREFERRED_FONT_KEYWORDS = [
    "byekan", "b yekan", "b_yekan", "yekan", "iranyekan", "iransans", "vazir",
    "dana", "shabnam", "sahel", "samim", "bnazanin", "bmitra", "tahoma", "segoeui", "arial", "micross",
]

DEFAULT_WINDOWS_FONT_NAMES = [
    "tahoma.ttf", "tahomabd.ttf",
    "segoeui.ttf", "segoeuib.ttf",
    "arial.ttf", "arialbd.ttf",
    "micross.ttf",
]

TEST_PERSIAN_GLYPHS = "\u067e\u06af\u0686\u0698\u06cc\u06a9\u06f0\u06f5"  # پ گ چ ژ ی ک ۰ ۵


def font_supports_persian(font_path: str) -> bool:
    try:
        f = ImageFont.truetype(font_path, 28)
        tofu_mask = bytes(f.getmask("\u0378"))
        for ch in TEST_PERSIAN_GLYPHS:
            m = f.getmask(ch)
            if m.size == (0, 0) or bytes(m) == tofu_mask:
                return False
        for tup in ARABIC_FORMS.values():
            for g in tup:
                if not g:
                    continue
                m = f.getmask(g)
                if m.size == (0, 0) or bytes(m) == tofu_mask:
                    return False
        for tup in LAM_ALEF_LIGATURES.values():
            for g in tup:
                m = f.getmask(g)
                if m.size == (0, 0) or bytes(m) == tofu_mask:
                    return False
        return True
    except Exception:
        return False


def discover_fonts(fonts_dir: Optional[str] = None) -> List[str]:
    found: List[str] = []

    search_custom_dirs = []
    if fonts_dir:
        search_custom_dirs.append(fonts_dir)
    default_assets_fonts = os.path.join(config.BASE_DIR, "assets", "fonts")
    if os.path.isdir(default_assets_fonts):
        search_custom_dirs.append(default_assets_fonts)

    for cdir in search_custom_dirs:
        if not os.path.isdir(cdir):
            continue
        for root, _, files in os.walk(cdir):
            for fname in files:
                if fname.lower().endswith((".ttf", ".otf")):
                    p = os.path.join(root, fname)
                    if font_supports_persian(p):
                        found.append(p)
        if found:
            found.sort()
            print(f"[+] Loaded {len(found)} custom Persian font(s) from: {cdir}")
            for fp in found:
                print(f"    - {os.path.basename(fp)}")
            return found

    search_dirs = [r"C:\Windows\Fonts", "/usr/share/fonts", "/usr/local/share/fonts"]
    for sdir in search_dirs:
        if not os.path.isdir(sdir):
            continue
        for fname in DEFAULT_WINDOWS_FONT_NAMES:
            cand = os.path.join(sdir, fname)
            if os.path.isfile(cand) and font_supports_persian(cand):
                found.append(cand)
        if found:
            break

    if not found:
        raise RuntimeError(
            "No Persian-capable sans-serif font found. Place Vazirmatn/IRANSans/BYekan .ttf in assets/fonts or pass --fonts_dir."
        )

    print(f"[+] Discovered {len(found)} verified sans-serif system font(s) (tip: put IRANSans/Vazirmatn/BYekan in assets/fonts/ for closest match):")
    for fp in found:
        print(f"    - {os.path.basename(fp)}")
    return found


# ==============================================================================
# Text Corpus (Built-in + optional Kaggle CSV loader)
# ==============================================================================
MALE_FIRST_NAMES = [
    "علی", "محمد", "حسین", "حسن", "رضا", "مهدی", "امیر", "سعید", "حمید", "مجید",
    "احمد", "محسن", "مصطفی", "مجتبی", "مرتضی", "صادق", "باقر", "جواد", "کاظم", "هادی",
    "ابراهیم", "اسماعیل", "یوسف", "داود", "سلیمان", "مسعود", "فرهاد", "بهرام", "کیوان", "پژمان",
    "آرش", "بابک", "پویا", "پوریا", "سینا", "نیما", "آرمان", "اشکان", "ایمان", "احسان",
    "پیمان", "سامان", "کامران", "مهران", "ساسان", "شایان", "عرفان", "کیان", "پارسا", "مانی",
    "میلاد", "میثم", "بهزاد", "فرزاد", "شهرام", "بهنام", "هومن", "رامین", "وحید", "نوید",
    "جابر", "یاسین", "سپهر", "صابر", "غلامرضا", "غلامعلی", "امیرحسین", "محمدمسعود", "آرتین",
    "نریمان", "یزدان", "گرشاسب", "سورنا", "سهراب", "برسام", "کیخسرو", "پیام", "خشایار", "دانیال",
    "کریم", "حامد", "تیرگان", "یاسر", "فربد", "افراسیاب", "گشتاسپ", "پرویز", "فریدون", "ادریس",
]

FEMALE_FIRST_NAMES = [
    "فاطمه", "زهرا", "مریم", "زینب", "نرگس", "سمیه", "سارا", "نیلوفر", "نگار", "نازنین",
    "شقایق", "مهسا", "مهتاب", "شبنم", "سمیرا", "شیما", "شیرین", "نسرین", "نسترن", "پریسا",
    "مبینا", "سمانه", "شکوفه", "بنفشه", "حمیرا", "پرنیان", "زیبا", "ویدا", "آریانا", "درسا",
    "آرزو", "آزاده", "بهاره", "ترانه", "حنانه", "ریحانه", "فرزانه", "افسانه", "الهام", "اکرم",
    "لیلا", "مینا", "مونا", "ندا", "رویا", "ستاره", "مهناز", "شهناز", "فریبا", "کیمیا",
    "یلدا", "یاسمن", "غزل", "هستی", "پگاه", "سحر", "معصومه", "عاطفه", "محدثه", "سوگند",
]

LAST_NAME_BASES = [
    "محمدی", "حسینی", "احمدی", "رضایی", "کریمی", "موسوی", "جعفری", "اکبری", "صادقی", "حیدری",
    "قاسمی", "مرادی", "رحیمی", "عباسی", "نوروزی", "سلیمانی", "کاظمی", "باقری", "زمانی", "شریفی",
    "امینی", "یزدانی", "تهرانی", "اصفهانی", "شیرازی", "تبریزی", "کرمانی", "اسدی", "خزایی", "میرزایی",
    "پورعلی", "علیزاده", "دارابی", "طلوعی", "زرگر", "امیرخانی", "شاهی", "رازی", "هراتی", "اقبالی",
    "اندیشه", "مهدوی", "فرزانه", "ارشادی", "شایگان", "عبادی", "داوری", "بحرینی", "اکرامی", "پرهیزگار",
    "دهقان", "کشاورز", "قنبری", "لطفی", "سعیدی", "حمیدی", "رشیدی", "افشار", "بختیاری", "جلالی",
    "نادری", "پویا", "صداقت", "اسکندری", "گودرزی", "رحمانی", "رمضانی", "عزیزی", "فتاحی", "خسروی",
]

LAST_NAME_SUFFIXES = ["", "", "", "", "پور", "زاده", "نیا", "وند", "فر", "راد", "نژاد", "ی", "یان", "آبادی", "خانی"]
PERSIAN_DIGIT_MAP = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def load_people_from_csv(csv_path: Optional[str] = None) -> List[Dict[str, str]]:
    """
    Loads person records from a single CSV with headers:
      id,first_name,last_name,father_name,full_name,gender
    """
    if not csv_path or not os.path.isfile(csv_path):
        return []

    records: List[Dict[str, str]] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []

        # Normalize header names (strip whitespace / lowercase)
        field_map = {h.strip().lower(): h for h in reader.fieldnames if h}
        required_cols = ("first_name", "last_name", "father_name")
        missing = [c for c in required_cols if c not in field_map]
        if missing:
            raise ValueError(
                f"CSV '{csv_path}' is missing required column(s): {missing}. "
                f"Expected headers: id,first_name,last_name,father_name,full_name,gender"
            )

        for row in reader:
            fn = (row.get(field_map["first_name"]) or "").strip()
            ln = (row.get(field_map["last_name"]) or "").strip()
            fa = (row.get(field_map["father_name"]) or "").strip()
            if not (fn and ln and fa):
                continue
            records.append({
                "id": (row.get(field_map["id"]) or "").strip() if "id" in field_map else "",
                "first_name": fn,
                "last_name": ln,
                "father_name": fa,
                "full_name": (row.get(field_map["full_name"]) or "").strip() if "full_name" in field_map else f"{fn} {ln}",
                "gender": (row.get(field_map["gender"]) or "").strip() if "gender" in field_map else "",
            })

    print(f"[+] Loaded {len(records):,} person record(s) from CSV: {csv_path}")
    return records


def generate_valid_national_id(use_persian_digits: bool = True) -> str:
    while True:
        first9 = [random.randint(0, 9) for _ in range(9)]
        if len(set(first9)) == 1:
            continue
        s = sum(first9[i] * (10 - i) for i in range(9))
        r = s % 11
        check = r if r < 2 else 11 - r
        code = "".join(str(d) for d in first9) + str(check)
        if len(set(code)) > 1:
            break
    return code.translate(PERSIAN_DIGIT_MAP) if use_persian_digits else code


def _random_jalali_tuple(year_min: int, year_max: int) -> Tuple[int, int, int]:
    year = random.randint(year_min, year_max)
    month = random.randint(1, 12)
    max_day = 31 if month <= 6 else (30 if month <= 11 else 29)
    day = random.randint(1, max_day)
    return (year, month, day)


def _format_jalali_date(date_tuple: Tuple[int, int, int], use_persian_digits: bool = True) -> str:
    year, month, day = date_tuple
    date_str = f"{year:04d}/{month:02d}/{day:02d}"
    return date_str.translate(PERSIAN_DIGIT_MAP) if use_persian_digits else date_str


def generate_birth_and_expiry_dates(
    birth_year_min: int = 1310,
    birth_year_max: int = 1390,
    expiry_year_min: int = 1400,
    expiry_year_max: int = 1418,
    use_persian_digits: bool = True,
) -> Tuple[str, str]:
    """
    Generates random Jalali (BirthDate, Endvalidate) ensuring strictly:
      Endvalidate > BirthDate
    """
    birth = _random_jalali_tuple(birth_year_min, birth_year_max)
    min_exp_y = max(expiry_year_min, birth[0] + 1)
    max_exp_y = max(expiry_year_max, min_exp_y + 10)
    while True:
        expiry = _random_jalali_tuple(min_exp_y, max_exp_y)
        if expiry > birth:
            break
    return (
        _format_jalali_date(birth, use_persian_digits=use_persian_digits),
        _format_jalali_date(expiry, use_persian_digits=use_persian_digits),
    )


def generate_card_data(
    people: Optional[List[Dict[str, str]]] = None,
    persian_digits_prob: float = 1.0,
    person_override: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    use_fa = random.random() < persian_digits_prob
    if person_override is not None:
        first_name = person_override["first_name"]
        last_name = person_override["last_name"]
        father_name = person_override["father_name"]
    elif people:
        person = random.choice(people)
        first_name = person["first_name"]
        last_name = person["last_name"]
        father_name = person["father_name"]
    else:
        first_name = random.choice(MALE_FIRST_NAMES + FEMALE_FIRST_NAMES)
        ln = random.choice(LAST_NAME_BASES)
        if random.random() < 0.25 and len(ln) <= 7:
            sfx = random.choice(LAST_NAME_SUFFIXES)
            if sfx and not ln.endswith(sfx):
                ln = ln + sfx
        last_name = ln
        father_name = random.choice(MALE_FIRST_NAMES)

    birth_date, expiry_date = generate_birth_and_expiry_dates(use_persian_digits=use_fa)
    return {
        "ID_Number": generate_valid_national_id(use_persian_digits=use_fa),
        "FirstName": first_name,
        "LastName": last_name,
        "BirthDate": birth_date,
        "FatherName": father_name,
        "Endvalidate": expiry_date,
    }


# ==============================================================================
# Realistic Iranian Smart National ID Card Layout & Background (1000 x 630)
# Matching real card geometry observed in sample1.jpg / sample2.jpg / sample3.jpg
# ==============================================================================
# Exact geometry measured directly on the cropped real blank template assets/front.png
# (3376x2106 aspect 1.603 -> scaled to 1000x624):
CARD_W = 1000
CARD_H = 624
DEFAULT_TEMPLATE_PATH = os.path.join(config.BASE_DIR, "assets", "front.png")

# Exact relative positions and font sizes measured on assets/front.png (1000x624)
# calibrated to real card glyph-height/row-span ratios:
#   IMG_20190717_124551.jpg -> id_h/span=0.074, med_h/span=0.066
#   Kaggle 6.jpg            -> id_h/span=0.075, med_h/span=0.068
#   Kaggle 12.jpg           -> id_h/span=0.072, med_h/span=0.065
#   front.png span = 481 - 169 = 312 px -> id_h~23px (fs=39), med_h~21px (fs=36)
#   (field_name, label_text, label_right_x, value_right_x, y_center, val_font_size, lbl_font_size)
FIELD_LAYOUT = [
    ("ID_Number",   "شماره ملی:",     950, 785, 169, 40, 24),
    ("FirstName",   "نام:",           950, 785, 235, 41, 23),
    ("LastName",    "نام خانوادگی:",  950, 778, 297, 41, 22),
    ("BirthDate",   "تاریخ تولد:",    950, 785, 362, 36, 22),
    ("FatherName",  "نام پدر:",       950, 780, 423, 41, 22),
    ("Endvalidate", "پایان اعتبار:",  950, 785, 481, 36, 21),
]


def build_iranian_id_card_background(w: int = CARD_W, h: int = CARD_H) -> np.ndarray:
    """
    Synthesizes the characteristic Iranian smart national ID card background:
    - Lavender / soft pink corners (top-left and bottom-right)
    - Sky-cyan / light turquoise center blending smoothly across the card
    - Faint arabesque/guilloche security curves & micro-texture
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w)
    yn = yy / float(h)

    # Base sky-cyan / light turquoise color (slightly jittered per card for lighting variety)
    cyan = np.array([
        168 + random.uniform(-12, 18),
        214 + random.uniform(-10, 14),
        232 + random.uniform(-10, 12),
    ], dtype=np.float32)

    # Soft pink / lavender corners matching real smart national ID cards
    pink = np.array([
        214 + random.uniform(-12, 15),
        186 + random.uniform(-10, 15),
        222 + random.uniform(-10, 15),
    ], dtype=np.float32)

    # Radial pink blends in top-left and bottom-right + soft edge warmth
    d_tl = np.exp(-((xn - 0.06) ** 2 / 0.09 + (yn - 0.14) ** 2 / 0.16))
    d_br = np.exp(-((xn - 0.94) ** 2 / 0.11 + (yn - 0.88) ** 2 / 0.18))
    d_bl = np.exp(-((xn - 0.08) ** 2 / 0.08 + (yn - 0.92) ** 2 / 0.12))
    pink_w = np.clip(0.85 * d_tl + 0.80 * d_br + 0.55 * d_bl, 0.0, 1.0)

    # Brighter center cyan glow behind text area
    center_glow = np.exp(-((xn - 0.55) ** 2 / 0.18 + (yn - 0.52) ** 2 / 0.25))
    bg = (1.0 - pink_w[:, :, None]) * cyan[None, None, :] + pink_w[:, :, None] * pink[None, None, :]
    bg += center_glow[:, :, None] * np.array([-8.0, 6.0, 10.0], dtype=np.float32)

    # Subtle arabesque / guilloche security arcs across the card
    overlay = bg.copy()
    line_color_cyan = (
        int(max(0, cyan[0] - 28)),
        int(max(0, cyan[1] - 20)),
        int(max(0, cyan[2] - 10)),
    )
    line_color_pink = (
        int(max(0, pink[0] - 18)),
        int(max(0, pink[1] - 28)),
        int(max(0, pink[2] - 15)),
    )

    # Wavy horizontal security guilloche bands
    for band_idx in range(9):
        base_y = int((band_idx + 0.5) * h / 9.0)
        amp = random.uniform(6, 14)
        freq = random.uniform(0.012, 0.024)
        phase = random.uniform(0, 2 * math.pi)
        pts = np.array(
            [[x, int(base_y + amp * math.sin(x * freq + phase))] for x in range(0, w, 12)],
            dtype=np.int32,
        )
        col = line_color_cyan if band_idx % 2 == 0 else line_color_pink
        cv2.polylines(overlay, [pts], False, col, thickness=1, lineType=cv2.LINE_AA)

    # Faint ornamental circular arcs near bottom-right & center (like real card motif)
    for _ in range(4):
        cx = int(random.uniform(0.45, 0.92) * w)
        cy = int(random.uniform(0.25, 0.90) * h)
        r = int(random.uniform(90, 210))
        cv2.circle(overlay, (cx, cy), r, line_color_pink, thickness=2, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), int(r * 0.78), line_color_cyan, thickness=1, lineType=cv2.LINE_AA)

    bg = cv2.addWeighted(overlay, 0.28, bg, 0.72, 0)

    # Very subtle laminated plastic surface noise
    noise = np.random.normal(0.0, random.uniform(1.2, 3.0), bg.shape).astype(np.float32)
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    return bg


def draw_text_right_aligned(
    draw: ImageDraw.ImageDraw,
    right_x: int,
    y_center: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    tracking: int = 0,
    slash_font: Optional[ImageFont.FreeTypeFont] = None,
    slash_y_offset: int = 0,
) -> Tuple[int, int, int, int]:
    """
    Draws text right-aligned at (right_x, y_center) and returns tight bbox (xmin, ymin, xmax, ymax).
    When tracking > 0 or slash_font is provided, draws char-by-char so '/' aligns vertically
    and matches the height of Persian digits (fixes BYekan+ Bold's tall high '/' glyph).
    """
    use_char_by_char = (tracking > 0 or (slash_font is not None and "/" in text)) and len(text) > 1
    if use_char_by_char:
        total_w = 0
        glyph_info = []
        min_top, max_bot = 9999, -9999
        for ch in text:
            use_f = slash_font if (ch == "/" and slash_font is not None) else font
            bb = draw.textbbox((0, 0), ch, font=use_f)
            gw = bb[2] - bb[0]
            glyph_info.append((ch, use_f, bb, gw))
            total_w += gw + tracking
            # Measure vertical baseline strictly from digits when present
            if ch != "/":
                min_top = min(min_top, bb[1])
                max_bot = max(max_bot, bb[3])
        if min_top > max_bot:
            for _, _, bb, _ in glyph_info:
                min_top = min(min_top, bb[1])
                max_bot = max(max_bot, bb[3])
        total_w -= tracking
        th = max_bot - min_top
        cur_x = right_x - total_w
        y_base = y_center - th // 2 - min_top
        digit_mid_y = y_center
        for ch, use_f, bb, gw in glyph_info:
            if ch == "/" and slash_font is not None:
                sh = bb[3] - bb[1]
                # Center '/' vertically on the exact midline of the Persian digits
                sy = digit_mid_y - sh // 2 - bb[1] + slash_y_offset
                draw.text((cur_x - bb[0], sy), ch, font=use_f, fill=fill)
            else:
                draw.text((cur_x - bb[0], y_base), ch, font=use_f, fill=fill)
            cur_x += gw + tracking
        return (right_x - total_w, y_center - th // 2, right_x, y_center + th // 2)
    else:
        bb = draw.textbbox((0, 0), text, font=font)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        x = right_x - tw - bb[0]
        y = y_center - th // 2 - bb[1]
        draw.text((x, y), text, font=font, fill=fill)
        return (right_x - tw, y_center - th // 2, right_x, y_center + th // 2)


def composite_printed_ink(card_img: Image.Image, ink_mask_img: Image.Image, ink_rgb: Tuple[int, int, int]) -> Image.Image:
    """
    Composites a grayscale text mask onto the card so it looks like REAL
    thermal-transfer ink printed on laminated PVC (NOT flat digital typing):
      - Subtle 3D embossed micro-bevel (faint highlight + faint shadow)
      - Soft dot-gain / ink spread (tiny sub-pixel Gaussian blur)
      - Micro ink-density variation (speckle inside strokes)
      - Multiply-like blending so underlying guilloche & card texture bleed through
    """
    base = np.array(card_img).astype(np.float32)
    h, w = base.shape[:2]

    mask = np.array(ink_mask_img).astype(np.float32) / 255.0

    # 1. Soft ink spread / dot-gain (eliminates razor-sharp digital vector edges)
    sigma = random.uniform(0.45, 0.78)
    mask_soft = cv2.GaussianBlur(mask, (3, 3), sigma)

    # 2. Subtle 3D embossed bevel: faint dark drop + faint bright rim
    shift_x, shift_y = random.choice([(1, 1), (-1, 1), (1, -1)])
    M_sh = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    M_hi = np.float32([[1, 0, -shift_x], [0, 1, -shift_y]])
    shadow_m = cv2.warpAffine(mask_soft, M_sh, (w, h), borderValue=0.0)
    hilite_m = cv2.warpAffine(mask_soft, M_hi, (w, h), borderValue=0.0)

    # Faint specular highlight on raised edge of printed ink
    hilite_strength = random.uniform(10.0, 22.0)
    base += (hilite_m * (1.0 - mask_soft))[:, :, None] * hilite_strength
    # Faint contact shadow on opposite edge
    shadow_strength = random.uniform(12.0, 24.0)
    base -= (shadow_m * (1.0 - mask_soft))[:, :, None] * shadow_strength

    # 3. Micro ink-density grain (simulates thermal printer ribbon texture)
    ink_grain = np.random.normal(1.0, 0.045, (h, w)).astype(np.float32)
    ink_alpha = np.clip(mask_soft * ink_grain * random.uniform(0.84, 0.94), 0.0, 0.96)

    # 4. Multiply-like absorption blend so security pattern & PVC texture show slightly through
    ink_color = np.array(ink_rgb, dtype=np.float32)[None, None, :]
    multiplied = (base / 255.0) * (ink_color / 255.0) * 255.0
    # Slight blend between multiplied ink and tinted ink color for realistic contrast
    printed = 0.55 * multiplied + 0.45 * ink_color

    out = base * (1.0 - ink_alpha[:, :, None]) + printed * ink_alpha[:, :, None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def add_scratches_and_cracks(arr: np.ndarray, do_scratches: bool = True, do_cracks: bool = True) -> np.ndarray:
    """
    Adds realistic laminated PVC card wear:
      - Hairline surface scratches / scuff marks (خط‌خطی شدن)
      - Branching translucent plastic cracks with dark+bright edge (ترک خوردگی)
    """
    h, w = arr.shape[:2]
    out = arr.copy().astype(np.float32)

    if do_scratches:
        num_scratches = random.randint(4, 14)
        scratch_layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(num_scratches):
            x1 = random.randint(int(w * 0.25), w - 1)
            y1 = random.randint(0, h - 1)
            length = random.randint(40, 260)
            angle = random.uniform(-math.pi, math.pi)
            x2 = int(x1 + length * math.cos(angle))
            y2 = int(y1 + length * math.sin(angle))
            thickness = random.choice([1, 1, 2])
            intensity = random.uniform(0.25, 0.75)
            # Occasional slight curve via polyline
            mx = (x1 + x2) // 2 + random.randint(-12, 12)
            my = (y1 + y2) // 2 + random.randint(-12, 12)
            pts = np.array([[x1, y1], [mx, my], [x2, y2]], dtype=np.int32)
            cv2.polylines(scratch_layer, [pts], False, intensity, thickness=thickness, lineType=cv2.LINE_AA)
        # Light translucent scuff scratches
        out += scratch_layer[:, :, None] * random.uniform(45.0, 95.0)

    if do_cracks:
        num_cracks = random.randint(1, 3)
        crack_dark = np.zeros((h, w), dtype=np.float32)
        crack_light = np.zeros((h, w), dtype=np.float32)
        for _ in range(num_cracks):
            # Start crack near text/card body so crops actually see it
            cx = random.randint(int(w * 0.42), int(w * 0.90))
            cy = random.randint(int(h * 0.12), int(h * 0.88))
            ang = random.uniform(-math.pi, math.pi)
            steps = random.randint(8, 18)
            pts = [(cx, cy)]
            for s_idx in range(steps):
                step_len = random.randint(14, 34)
                ang += random.uniform(-0.45, 0.45)
                cx = int(np.clip(cx + step_len * math.cos(ang), 0, w - 1))
                cy = int(np.clip(cy + step_len * math.sin(ang), 0, h - 1))
                pts.append((cx, cy))
                # Occasional short branch crack
                if random.random() < 0.25 and s_idx > 1:
                    bx, by = cx, cy
                    bang = ang + random.choice([-1, 1]) * random.uniform(0.5, 1.1)
                    bpts = [(bx, by)]
                    for _ in range(random.randint(2, 5)):
                        blen = random.randint(10, 22)
                        bang += random.uniform(-0.35, 0.35)
                        bx = int(np.clip(bx + blen * math.cos(bang), 0, w - 1))
                        by = int(np.clip(by + blen * math.sin(bang), 0, h - 1))
                        bpts.append((bx, by))
                    barr = np.array(bpts, dtype=np.int32)
                    cv2.polylines(crack_dark, [barr], False, 0.65, thickness=1, lineType=cv2.LINE_AA)
                    cv2.polylines(crack_light, [barr + np.array([1, 1])], False, 0.55, thickness=1, lineType=cv2.LINE_AA)

            parr = np.array(pts, dtype=np.int32)
            thick = random.choice([1, 1, 2])
            cv2.polylines(crack_dark, [parr], False, random.uniform(0.6, 0.9), thickness=thick, lineType=cv2.LINE_AA)
            cv2.polylines(crack_light, [parr + np.array([1, 1])], False, random.uniform(0.45, 0.8), thickness=1, lineType=cv2.LINE_AA)

        out -= crack_dark[:, :, None] * random.uniform(55.0, 95.0)
        out += crack_light[:, :, None] * random.uniform(40.0, 75.0)

    return np.clip(out, 0, 255).astype(np.uint8)


def apply_subtle_lighting(img: Image.Image) -> Image.Image:
    """
    Very light natural ambient lighting & camera texture applied to ALL cards
    so even 'clean' cards look photographed rather than digitally exported.
    """
    arr = np.array(img).astype(np.float32)
    h, w = arr.shape[:2]

    x_grad = np.linspace(random.uniform(-12, 12), random.uniform(-12, 12), w, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(random.uniform(-8, 8), random.uniform(-8, 8), h, dtype=np.float32)[:, None, None]
    arr += x_grad + y_grad

    if random.random() < 0.35:
        noise = np.random.normal(0.0, random.uniform(1.0, 2.2), arr.shape).astype(np.float32)
        arr += noise

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    quality = random.randint(82, 95)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        arr = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return Image.fromarray(arr)


def apply_damage_effects(img: Image.Image) -> Image.Image:
    """
    Stronger real-world defects applied to ~40% of generated cards:
      - Surface scratches / scuffs (خط‌خطی شدن)
      - Branching plastic cracks (ترک خوردگی)
      - Focus or motion blur (بلور)
      - Glare / shadow / sensor noise / JPEG compression
    """
    arr = np.array(img).astype(np.float32)
    h, w = arr.shape[:2]

    # Pick at least 1-2 visible defect types per damaged card
    do_scratches = random.random() < 0.65
    do_cracks = random.random() < 0.55
    do_blur = random.random() < 0.60
    if not (do_scratches or do_cracks or do_blur):
        do_blur = True

    # 1. Directional lighting / harsh shadow or glare spot
    if random.random() < 0.70:
        x_grad = np.linspace(random.uniform(-34, 28), random.uniform(-28, 34), w, dtype=np.float32)[None, :, None]
        y_grad = np.linspace(random.uniform(-20, 20), random.uniform(-20, 20), h, dtype=np.float32)[:, None, None]
        arr += x_grad + y_grad
    if random.random() < 0.45:
        cx = random.uniform(0.25, 0.9) * w
        cy = random.uniform(0.15, 0.85) * h
        rx = random.uniform(0.14, 0.30) * w
        ry = random.uniform(0.14, 0.30) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        glare = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        arr += glare[:, :, None] * random.uniform(18.0, 42.0)

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # 2. Scratches & cracks
    if do_scratches or do_cracks:
        arr = add_scratches_and_cracks(arr, do_scratches=do_scratches, do_cracks=do_cracks)

    # 3. Blur (out-of-focus or camera motion blur)
    if do_blur:
        if random.random() < 0.65:
            k = random.choice([3, 5])
            arr = cv2.GaussianBlur(arr, (k, k), random.uniform(0.7, 1.8))
        else:
            k = random.choice([5, 7])
            kernel = np.zeros((k, k), dtype=np.float32)
            if random.random() < 0.7:
                kernel[k // 2, :] = 1.0 / k
            else:
                kernel[:, k // 2] = 1.0 / k
            arr = cv2.filter2D(arr, -1, kernel)

    # 4. Sensor noise
    if random.random() < 0.55:
        noise = np.random.normal(0.0, random.uniform(2.5, 7.5), arr.shape).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 5. Stronger JPEG compression artifacts
    quality = random.randint(42, 78)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        arr = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return Image.fromarray(arr)


def render_synthetic_card(
    field_values: Dict[str, str],
    font_path: str,
    reshape_fn,
    template_path: Optional[str] = None,
    degrade: bool = True,
) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """
    Renders a full synthetic Iranian Smart National ID Card (1000x624) with
    realistic thermal-printed 3D/multiply ink compositing.
    If degrade=True, applies realistic wear/damage (blur, scratches, cracks, glare).
    """
    if template_path and os.path.isfile(template_path):
        with Image.open(template_path) as tmpl:
            card_img = tmpl.convert("RGB").resize((CARD_W, CARD_H), Image.Resampling.BILINEAR)
    else:
        bg_arr = build_iranian_id_card_background(CARD_W, CARD_H)
        card_img = Image.fromarray(bg_arr)

    draw = ImageDraw.Draw(card_img)

    # Draw labels & decorative elements only if no external template is provided
    using_template = bool(template_path and os.path.isfile(template_path))
    if not using_template:
        hdr_font = ImageFont.truetype(font_path, 19)
        draw_text_right_aligned(draw, 955, 118, reshape_fn("جمهوری اسلامی ایران"), hdr_font, (34, 98, 72))

        title_font = ImageFont.truetype(font_path, 38)
        title_txt = reshape_fn("کارت هوشمند ملی")
        tbb = draw.textbbox((0, 0), title_txt, font=title_font)
        tw = tbb[2] - tbb[0]
        draw.text((535 - tw // 2 - tbb[0], 78 - tbb[1]), title_txt, font=title_font, fill=(138, 28, 38))

        px1, py1, px2, py2 = 95, 165, 345, 455
        draw.rectangle([px1, py1, px2, py2], fill=(210, 218, 224), outline=(170, 185, 195), width=2)
        draw.ellipse([172, 200, 268, 308], fill=(155, 162, 168))
        draw.chord([122, 315, 318, 495], start=180, end=360, fill=(130, 138, 145))

        rcx, rcy = 148, 528
        for a in range(0, 360, 30):
            rad = math.radians(a)
            ox = rcx + int(28 * math.cos(rad))
            oy = rcy + int(28 * math.sin(rad))
            draw.ellipse([ox - 8, oy - 8, ox + 8, oy + 8], fill=(82, 52, 38))
        draw.ellipse([rcx - 16, rcy - 16, rcx + 16, rcy + 16], fill=(182, 168, 152))
        draw.ellipse([rcx - 8, rcy - 8, rcx + 8, rcy + 8], fill=(82, 52, 38))

    # Field colors matching real printed charcoal ink (never pure #000000)
    label_color = (random.randint(25, 45), random.randint(88, 118), random.randint(68, 92))
    ink_val = random.randint(36, 62)
    value_color = (ink_val, ink_val + random.randint(0, 6), ink_val + random.randint(4, 10))

    # Very subtle alignment jitter matching real card printing tolerance
    global_dx = random.randint(-3, 3) if using_template else random.randint(-10, 10)
    global_dy = random.randint(-2, 2) if using_template else random.randint(-8, 8)

    # Render all field VALUES onto a grayscale ink mask for realistic 3D/multiply compositing
    ink_mask = Image.new("L", (CARD_W, CARD_H), 0)
    ink_draw = ImageDraw.Draw(ink_mask)

    field_bboxes: Dict[str, Tuple[int, int, int, int]] = {}
    for fname, label_text, lbl_rx, val_rx, yc, val_fs, lbl_fs in FIELD_LAYOUT:
        val_text = field_values[fname]
        val_font = ImageFont.truetype(font_path, val_fs + random.randint(-1, 1))
        lbl_font = ImageFont.truetype(font_path, lbl_fs)

        if not using_template:
            draw_text_right_aligned(
                draw, lbl_rx + global_dx, yc + global_dy, reshape_fn(label_text), lbl_font, label_color
            )

        if fname == "ID_Number":
            # Calibrated 1:1 to IMG_20190717_124551.jpg (218x23)
            tracking = random.randint(3, 4)
            slash_font = None
            slash_y_offset = 0
        elif fname in ("BirthDate", "Endvalidate"):
            # Calibrated 1:1 to IMG_20190717_124551.jpg (205x21 / 206x21) with centered '/'
            actual_fs = val_font.size
            tracking = random.randint(5, 6)
            slash_font = ImageFont.truetype(font_path, int(round(actual_fs * 0.80)))
            slash_y_offset = 1
        else:
            tracking = 0
            slash_font = None
            slash_y_offset = 0

        xmin, ymin, xmax, ymax = draw_text_right_aligned(
            ink_draw,
            val_rx + global_dx,
            yc + global_dy,
            reshape_fn(val_text),
            val_font,
            255,
            tracking=tracking,
            slash_font=slash_font,
            slash_y_offset=slash_y_offset,
        )
        field_bboxes[fname] = (xmin, ymin, xmax, ymax)

    # Composite values onto card like real laminated thermal-transfer printed ink
    card_img = composite_printed_ink(card_img, ink_mask, value_color)

    # Clean cards get subtle ambient lighting; 40% damaged cards get blur/scratches/cracks/glare
    if degrade:
        card_img = apply_damage_effects(card_img)
    else:
        card_img = apply_subtle_lighting(card_img)

    return card_img, field_bboxes


# ==============================================================================
# Main Generation Pipeline (Outputs OCR crops + optional full cards/YOLO labels)
# ==============================================================================
def synthesize_dataset(
    num_cards: int = 500,
    val_split: float = 0.15,
    output_crops_dir: Optional[str] = None,
    train_file: Optional[str] = None,
    val_file: Optional[str] = None,
    fonts_dir: Optional[str] = None,
    template_path: Optional[str] = None,
    csv_path: Optional[str] = None,
    save_cards_dir: Optional[str] = None,
    degrade: bool = True,
    degrade_prob: float = 0.40,
    persian_digits_prob: float = 1.0,
    include_label_in_crop: bool = True,
    seed: Optional[int] = None,
):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if output_crops_dir is None:
        output_crops_dir = os.path.join(config.DATA_DIR, "synth_crops")
    if train_file is None:
        train_file = os.path.join(config.DATA_DIR, "synth_train.txt")
    if val_file is None:
        val_file = os.path.join(config.DATA_DIR, "synth_val.txt")
    if template_path is None and os.path.isfile(DEFAULT_TEMPLATE_PATH):
        template_path = DEFAULT_TEMPLATE_PATH

    output_crops_dir = os.path.abspath(output_crops_dir)
    train_file = os.path.abspath(train_file)
    val_file = os.path.abspath(val_file)

    os.makedirs(output_crops_dir, exist_ok=True)
    os.makedirs(os.path.dirname(train_file), exist_ok=True)
    os.makedirs(os.path.dirname(val_file), exist_ok=True)
    if save_cards_dir:
        save_cards_dir = os.path.abspath(save_cards_dir)
        os.makedirs(save_cards_dir, exist_ok=True)

    print("=" * 70)
    print("  Realistic Iranian Smart National ID Card OCR & Layout Synthesizer")
    print("=" * 70)
    fonts = discover_fonts(fonts_dir)
    reshape_fn = make_text_renderer()
    people = load_people_from_csv(csv_path)
    if not people:
        print("[*] No CSV provided (or file not found) -> using built-in Persian name lists.")
    converter = CTCLabelConverter(config.ALL_CHARS)

    print(f"[*] Generating {num_cards:,} full cards -> ~{num_cards * len(FIELD_LAYOUT):,} OCR field crops")
    print(f"[*] Output Crops Dir   : {output_crops_dir}")
    print(f"[*] External Template  : {template_path if template_path else 'Built-in Iranian Smart Card layout'}")
    print(f"[*] Damage Effects     : {'ON (' + str(int(degrade_prob * 100)) + '% degraded / ' + str(int((1 - degrade_prob) * 100)) + '% clean printed)' if degrade else 'OFF'} | Persian digits: {int(persian_digits_prob * 100)}%")

    all_samples: List[Tuple[str, str]] = []
    field_counts = {item[0]: 0 for item in FIELD_LAYOUT}
    crop_counter = 0
    degraded_cards = 0

    field_meta = {item[0]: item for item in FIELD_LAYOUT}

    # Shuffled deck guarantees 100% random order across the CSV with no repeats until exhausted
    people_deck: List[Dict[str, str]] = []

    def _next_person() -> Optional[Dict[str, str]]:
        if not people:
            return None
        if not people_deck:
            people_deck.extend(people)
            random.shuffle(people_deck)
        return people_deck.pop()

    for card_idx in range(num_cards):
        field_values = generate_card_data(
            people,
            persian_digits_prob=persian_digits_prob,
            person_override=_next_person(),
        )
        font_path = random.choice(fonts)
        is_degraded = degrade and (random.random() < degrade_prob)
        if is_degraded:
            degraded_cards += 1

        card_img, bboxes = render_synthetic_card(
            field_values=field_values,
            font_path=font_path,
            reshape_fn=reshape_fn,
            template_path=template_path,
            degrade=is_degraded,
        )

        if save_cards_dir:
            card_path = os.path.join(save_cards_dir, f"card_{card_idx:05d}.jpg")
            card_img.save(card_path, quality=92)

        cw, ch = card_img.size
        for fname, (xmin, ymin, xmax, ymax) in bboxes.items():
            raw_val = field_values[fname]
            norm_val = converter.normalize(raw_val)
            clean_val = "".join(c for c in norm_val if c in converter.char2idx).strip()
            if not clean_val:
                continue

            if include_label_in_crop:
                # Full-row crop matching YOLO detector output: includes the green label
                # (e.g. "شماره ملی : ۲۳۱۹۵۰۴۵۷۹") on the right AND the printed value on the left.
                lbl_rx = field_meta[fname][2]
                pad_l = random.randint(10, 26)
                pad_r = random.randint(10, 24)
                pad_t = random.randint(7, 13)
                pad_b = random.randint(7, 13)
                c_xmin = max(0, xmin - pad_l)
                c_ymin = max(0, ymin - pad_t)
                c_xmax = min(cw, max(xmax, lbl_rx) + pad_r)
                c_ymax = min(ch, ymax + pad_b)
            else:
                pad_l = random.randint(6, 18)
                pad_r = random.randint(4, 10)
                pad_t = random.randint(5, 12)
                pad_b = random.randint(5, 12)
                c_xmin = max(0, xmin - pad_l)
                c_ymin = max(0, ymin - pad_t)
                c_xmax = min(cw, xmax + pad_r)
                c_ymax = min(ch, ymax + pad_b)

            if c_xmax <= c_xmin or c_ymax <= c_ymin:
                continue

            crop = card_img.crop((c_xmin, c_ymin, c_xmax, c_ymax))

            # Mild crop rotation only on degraded cards
            if is_degraded and random.random() < 0.45:
                angle = random.uniform(-2.0, 2.0)
                crop_arr = np.array(crop)
                M = cv2.getRotationMatrix2D((crop_arr.shape[1] / 2.0, crop_arr.shape[0] / 2.0), angle, 1.0)
                med = tuple(int(v) for v in np.median(crop_arr.reshape(-1, 3), axis=0))
                crop_arr = cv2.warpAffine(
                    crop_arr, M, (crop_arr.shape[1], crop_arr.shape[0]),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=med,
                )
                crop = Image.fromarray(crop_arr)

            crop_filename = f"synth_c{card_idx:05d}_{crop_counter:06d}_{fname}.png"
            crop_path = os.path.join(output_crops_dir, crop_filename)
            crop.save(crop_path)

            all_samples.append((crop_path, clean_val))
            field_counts[fname] += 1
            crop_counter += 1

        if (card_idx + 1) % max(1, num_cards // 10) == 0 or (card_idx + 1) == num_cards:
            print(f"    -> Cards: {card_idx + 1:,}/{num_cards:,} ({(card_idx + 1) * 100 / num_cards:.0f}%) | Crops: {len(all_samples):,}")

    random.shuffle(all_samples)
    if val_split > 0 and len(all_samples) > 1:
        split_idx = int(len(all_samples) * (1.0 - val_split))
        train_samples = all_samples[:split_idx]
        val_samples = all_samples[split_idx:]
    else:
        train_samples = all_samples
        val_samples = []

    with open(train_file, "w", encoding="utf-8") as f:
        for p, lbl in train_samples:
            f.write(f"{p}\t{lbl}\n")
    with open(val_file, "w", encoding="utf-8") as f:
        for p, lbl in val_samples:
            f.write(f"{p}\t{lbl}\n")

    print("-" * 70)
    print(f"[+] Done! Generated {num_cards:,} cards ({degraded_cards:,} degraded = {degraded_cards * 100 / max(num_cards, 1):.1f}%, {num_cards - degraded_cards:,} clean) and {len(all_samples):,} OCR crops.")
    print(f"    - Train ({len(train_samples):,}) : {train_file}")
    print(f"    - Val   ({len(val_samples):,}) : {val_file}")
    if save_cards_dir:
        print(f"    - Full Cards Saved  : {save_cards_dir}")
    print("[*] Field Breakdown:")
    for fn, cnt in field_counts.items():
        print(f"    - {fn:<14}: {cnt:,}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthesize realistic Iranian Smart National ID cards and OCR crops")
    parser.add_argument("--num_cards", type=int, default=500, help="Number of full cards to synthesize (6 OCR crops per card)")
    parser.add_argument("--val_split", type=float, default=0.15, help="Validation split ratio (default: 0.15)")
    parser.add_argument("--output_dir", type=str, default=os.path.join("data", "synth_crops"), help="Directory to save generated OCR crops")
    parser.add_argument("--train_file", type=str, default=os.path.join("data", "synth_train.txt"), help="Output train label file")
    parser.add_argument("--val_file", type=str, default=os.path.join("data", "synth_val.txt"), help="Output val label file")
    parser.add_argument("--fonts_dir", type=str, default=None, help="Folder containing Persian TTF/OTF fonts (e.g. IRANSans, Vazirmatn, BYekan)")
    parser.add_argument("--template", type=str, default=None, help="Optional blank Iranian National ID card template image")
    parser.add_argument("--csv", type=str, default=None, help="CSV file with headers: id,first_name,last_name,father_name,full_name,gender")
    parser.add_argument("--save_cards_dir", type=str, default=None, help="Optional folder to save full rendered card images")
    parser.add_argument("--no_degrade", action="store_true", help="Disable damage effects (blur, scratches, cracks)")
    parser.add_argument("--degrade_prob", type=float, default=0.40, help="Fraction of cards with damage effects (default: 0.40 = 40%%)")
    parser.add_argument("--persian_digits_prob", type=float, default=1.0, help="Probability of using Persian digits (default: 1.0 = 100%% Persian)")
    parser.add_argument("--crop_value_only", action="store_true", help="Crop only the field value (default: include green field label + value)")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducibility (default: random each run)")
    args = parser.parse_args()

    synthesize_dataset(
        num_cards=args.num_cards,
        val_split=args.val_split,
        output_crops_dir=args.output_dir,
        train_file=args.train_file,
        val_file=args.val_file,
        fonts_dir=args.fonts_dir,
        template_path=args.template,
        csv_path=args.csv,
        save_cards_dir=args.save_cards_dir,
        degrade=not args.no_degrade,
        degrade_prob=args.degrade_prob,
        persian_digits_prob=args.persian_digits_prob,
        include_label_in_crop=not args.crop_value_only,
        seed=args.seed,
    )
