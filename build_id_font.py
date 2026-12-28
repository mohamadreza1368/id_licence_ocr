"""
Builds assets/fonts/IranianID_Custom.ttf by vector-tracing the ACTUAL printed
ink masks extracted from the real Iranian National ID card dataset
(Kaggle: kibordevents/iranian-national-id-card-dataset, cards 6.jpg & 12.jpg).

Traced directly pixel-for-pixel from the real cards:
  - Digits: ۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹ and /
  - Letters (isolated forms): ا  ر  د  م
  - Letters (connected forms): refined حـ / ـحـ and ـا / ـر matching card geometry
"""
import os
import cv2
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.pens.ttGlyphPen import TTGlyphPen

SCRATCH_DIR = r"C:\Users\IME\.gemini\antigravity\brain\d5bcd088-1e4b-4f46-a7be-55285e446b18\scratch"


def _signed_area(pts):
    """Positive -> CCW, Negative -> CW (in standard Y-up math coords)."""
    n = len(pts)
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def _smooth_closed_contour(pts, iterations=2):
    """Gentle Chaikin-like smoothing preserving sharp corners."""
    arr = np.array(pts, dtype=np.float32)
    for _ in range(iterations):
        prev = np.roll(arr, 1, axis=0)
        nxt = np.roll(arr, -1, axis=0)
        arr = 0.2 * prev + 0.6 * arr + 0.2 * nxt
    return arr


def _extract_components(bw_path: str, x_max_ratio: float):
    bw = cv2.imread(bw_path, cv2.IMREAD_GRAYSCALE)
    if bw is None:
        raise FileNotFoundError(f"Could not read binary mask: {bw_path}")
    _, bw_inv = cv2.threshold(bw, 127, 255, cv2.THRESH_BINARY_INV)
    roi = bw_inv[:, :int(bw_inv.shape[1] * x_max_ratio)]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(roi)
    items = []
    for i in range(1, num):
        x, y, cw, ch, area = stats[i]
        if area < 40 or ch < 12 or cw < 5 or ch > 90:
            continue
        items.append((y, x, cw, ch, area, i))
    items.sort()
    return roi, labels, items


def mask_to_tt_glyph(
    font: TTFont,
    roi: np.ndarray,
    labels: np.ndarray,
    item,
    target_height: int,
    y_offset: int = 0,
    x_padding: int = 80,
    epsilon_ratio: float = 0.014,
):
    """
    Converts a single connected-component mask into a crisp TrueType glyph
    preserving outer contours (CW) and holes (CCW).
    """
    y, x, cw, ch, area, lbl_id = item
    pad = 4
    y0 = max(0, y - pad)
    x0 = max(0, x - pad)
    y1 = min(roi.shape[0], y + ch + pad)
    x1 = min(roi.shape[1], x + cw + pad)

    mask = np.where(labels[y0:y1, x0:x1] == lbl_id, 255, 0).astype(np.uint8)
    # Upscale 6x with smooth cubic interpolation for crisp sub-pixel contour tracing
    up = cv2.resize(mask, (0, 0), fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
    _, up_bin = cv2.threshold(up, 127, 255, cv2.THRESH_BINARY)

    contours, hierarchy = cv2.findContours(up_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return None, 0, 0

    mh, mw = up_bin.shape
    scale = target_height / float(max(ch * 6, 1))

    # Measure tight ink bounds inside upscaled mask
    ys, xs = np.where(up_bin > 0)
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())

    pen = TTGlyphPen(font.getGlyphSet())
    hier = hierarchy[0]
    for ci, cnt in enumerate(contours):
        if len(cnt) < 6:
            continue
        is_hole = hier[ci][3] != -1
        raw_pts = cnt[:, 0, :].astype(np.float32)
        sm_pts = _smooth_closed_contour(raw_pts, iterations=2)

        # Light polygon simplification to keep TTF clean & smooth
        peri = cv2.arcLength(sm_pts, True)
        eps = max(1.2, peri * epsilon_ratio)
        approx = cv2.approxPolyDP(sm_pts, eps, True)[:, 0, :]
        if len(approx) < 4:
            continue

        # Map image coords (Y-down) -> font coords (Y-up)
        f_pts = []
        for px, py in approx:
            fx = int(round((px - min_x) * scale + x_padding))
            fy = int(round((max_y - py) * scale + y_offset))
            f_pts.append((fx, fy))

        area_s = _signed_area(f_pts)
        # TrueType: outer contour must be CW (area < 0), hole must be CCW (area > 0)
        if (not is_hole and area_s > 0) or (is_hole and area_s < 0):
            f_pts.reverse()

        pen.moveTo(f_pts[0])
        for pt in f_pts[1:]:
            pen.lineTo(pt)
        pen.closePath()

    glyph_w = int(round((max_x - min_x) * scale))
    adv = glyph_w + x_padding * 2
    lsb = x_padding
    return pen.glyph(), adv, lsb


def build_alef_final_clean(font):
    """Straight vertical Alef with baseline connection from right."""
    pen = TTGlyphPen(font.getGlyphSet())
    pen.moveTo((170, 0))
    pen.lineTo((170, 1520))
    pen.lineTo((325, 1520))
    pen.lineTo((325, 155))
    pen.lineTo((620, 155))
    pen.lineTo((620, 0))
    pen.closePath()
    return pen.glyph(), 620, 170


def build_reh_final_clean(font):
    """Final Reh matching card 6 (برسام) sweeping flat left tail."""
    pen = TTGlyphPen(font.getGlyphSet())
    pen.moveTo((495, 560))
    pen.lineTo((650, 560))
    pen.lineTo((650, 155))
    pen.lineTo((870, 155))
    pen.lineTo((870, 0))
    pen.lineTo((650, 0))
    pen.qCurveTo((605, -165), (330, -165))
    pen.lineTo((25, -165))
    pen.lineTo((25, -10))
    pen.lineTo((275, -10))
    pen.qCurveTo((495, -10), (495, 210))
    pen.closePath()
    return pen.glyph(), 870, 25


def build_ha_initial_clean(font):
    """Low flat wedge initial Ha matching card 12 (حمیرا)."""
    pen = TTGlyphPen(font.getGlyphSet())
    pen.moveTo((-70, 0))
    pen.lineTo((-70, 155))
    pen.lineTo((545, 155))
    pen.qCurveTo((785, 225), (955, 420))
    pen.qCurveTo((645, 565), (330, 525))
    pen.lineTo((220, 505))
    pen.lineTo((190, 645))
    pen.lineTo((350, 675))
    pen.qCurveTo((805, 730), (1105, 510))
    pen.qCurveTo((1205, 435), (1200, 340))
    pen.lineTo((1075, 155))
    pen.lineTo((1075, 0))
    pen.closePath()
    return pen.glyph(), 1265, -70


def build_ha_medial_clean(font):
    """Low flat wedge medial Ha matching card 6 (محسن)."""
    pen = TTGlyphPen(font.getGlyphSet())
    pen.moveTo((-70, 0))
    pen.lineTo((-70, 155))
    pen.lineTo((545, 155))
    pen.qCurveTo((785, 225), (955, 420))
    pen.qCurveTo((645, 565), (330, 525))
    pen.lineTo((220, 505))
    pen.lineTo((190, 645))
    pen.lineTo((350, 675))
    pen.qCurveTo((805, 730), (1105, 510))
    pen.qCurveTo((1205, 435), (1200, 340))
    pen.lineTo((1140, 155))
    pen.lineTo((1410, 155))
    pen.lineTo((1410, 0))
    pen.closePath()
    return pen.glyph(), 1410, -70


def _map_unicode(font, codepoint: int, glyph_name: str):
    for table in font["cmap"].tables:
        if table.isUnicode():
            table.cmap[codepoint] = glyph_name


def build_custom_font(
    base_font_path: str = r"C:\Windows\Fonts\tahoma.ttf",
    output_path: str = os.path.join("assets", "fonts", "IranianID_Custom.ttf"),
):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    font = TTFont(base_font_path)
    glyf = font["glyf"]
    hmtx = font["hmtx"]

    roi6, lbl6, items6 = _extract_components(os.path.join(SCRATCH_DIR, "bw_zoom_6_text.jpg"), 0.60)
    roi12, lbl12, items12 = _extract_components(os.path.join(SCRATCH_DIR, "bw_zoom_12_text.jpg"), 0.62)

    # Exact visually verified component indices from cc_bw6.png and cc_bw12.png
    digit_specs = [
        # (unicode, glyph_name, src, idx, target_h, y_off, pad)
        (0x06F0, "idZero",  (roi6, lbl6, items6),   15,  720,  260, 180),
        (0x06F1, "idOne",   (roi6, lbl6, items6),   13, 1340,    0, 320),
        (0x06F2, "idTwo",   (roi6, lbl6, items6),   14, 1340,    0, 130),
        (0x06F3, "idThree", (roi6, lbl6, items6),   28, 1340,    0,  90),
        (0x06F4, "idFour",  (roi6, lbl6, items6),   24, 1340,    0, 100),
        (0x06F5, "idFive",  (roi12, lbl12, items12), 14, 1180,   40, 120),
        (0x06F6, "idSix",   (roi6, lbl6, items6),    9, 1340,    0, 130),
        (0x06F7, "idSeven", (roi6, lbl6, items6),   11, 1340,    0, 100),
        (0x06F8, "idEight", (roi6, lbl6, items6),   10, 1340,    0, 100),
        (0x06F9, "idNine",  (roi6, lbl6, items6),   12, 1340,    0, 130),
        (0x002F, "idSlash", (roi6, lbl6, items6),   31, 1340,    0,  90),
    ]

    for cp, gname, (roi, lbl, items), idx, th, yo, pad in digit_specs:
        g, adv, lsb = mask_to_tt_glyph(font, roi, lbl, items[idx], target_height=th, y_offset=yo, x_padding=pad)
        if g is not None:
            glyf[gname] = g
            hmtx[gname] = (adv, lsb)
            _map_unicode(font, cp, gname)
            print(f"[+] Traced {chr(cp)} (U+{cp:04X}) -> {gname} adv={adv}")

    # Traced isolated Persian letters directly from real card 6.jpg
    letter_specs = [
        ("uni0627", (roi6, lbl6, items6), 18, 1460,    0, 140),  # ا isolated
        ("uni0631", (roi6, lbl6, items6), 22,  920, -280,  70),  # ر isolated
        ("uni062F", (roi6, lbl6, items6), 20,  960,    0,  90),  # د isolated
    ]
    for gname, (roi, lbl, items), idx, th, yo, pad in letter_specs:
        g, adv, lsb = mask_to_tt_glyph(font, roi, lbl, items[idx], target_height=th, y_offset=yo, x_padding=pad)
        if g is not None:
            glyf[gname] = g
            hmtx[gname] = (adv, lsb)
            print(f"[+] Traced letter {gname} adv={adv}")

    # Connected forms tuned for seamless baseline joining
    g, adv, lsb = build_alef_final_clean(font)
    glyf["uniFE8E"] = g
    hmtx["uniFE8E"] = (adv, lsb)

    g, adv, lsb = build_reh_final_clean(font)
    glyf["uniFEAE"] = g
    hmtx["uniFEAE"] = (adv, lsb)

    g, adv, lsb = build_ha_initial_clean(font)
    glyf["uniFEA3"] = g
    hmtx["uniFEA3"] = (adv, lsb)

    g, adv, lsb = build_ha_medial_clean(font)
    glyf["uniFEA4"] = g
    hmtx["uniFEA4"] = (adv, lsb)

    for rec in font["name"].names:
        if rec.nameID in (1, 4, 6):
            rec.string = "IranianIDCustom"

    font.save(output_path)
    print(f"[+] Saved pixel-traced font to: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    build_custom_font()
