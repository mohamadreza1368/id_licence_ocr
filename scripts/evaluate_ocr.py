"""ارزیابی دقت خروجی‌های OCR کارت ملی در مقایسه با پوشه‌ی Ground Truth.

استفاده:
    python scripts/evaluate_ocr.py --gt path/to/ground_truth_jsons
    python scripts/evaluate_ocr.py --gt path/to/gt --pred results.json --report report.json
    python scripts/evaluate_ocr.py --gt path/to/gt --pred data/outputs --csv mismatches.csv

معیارهای محاسبه‌شده (هم به‌صورت خام/Strict و هم نرمال‌شده برای فارسی و ارقام):
    - Card Exact Match (تطبیق کامل هر ۶ فیلد کارت)
    - Field Exact Match (دقت دقیق به‌ازای هر فیلد + میانگین کل)
    - CER (Character Error Rate) و Character Accuracy (1 - CER)
    - WER (Word Error Rate) و Word Accuracy (1 - WER)
    - Similarity (شباهت مبتنی بر فاصله‌ی لونشتاین)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import settings  # noqa: E402
from src.prompt import FIELDS  # noqa: E402
from src.storage import _slug  # noqa: E402

_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_CHAR_TRANS = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "ؤ": "و", "إ": "ا", "أ": "ا", "\u200c": " "})
_TS_SUFFIX_RE = re.compile(r"_\d{6}_\d{6}$")


def normalize_text(value: str) -> str:
    """نرمال‌سازی متن فارسی و ارقام برای مقایسه‌ی منصفانه‌ی OCR."""
    text = (value or "").strip()
    text = text.translate(_DIGIT_TRANS).translate(_CHAR_TRANS)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    """فاصله‌ی ویرایشی لونشتاین (برای کاراکتر یا توکن کلمه)."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _normalize_card(raw: dict) -> dict[str, str]:
    return {field: "" if raw.get(field) is None else str(raw.get(field)).strip() for field in FIELDS}


def _load_json(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"فایل JSON آبجکت نیست: {path}")
    return _normalize_card(data)


def _load_pred_source(pred_path: Path) -> tuple[dict[str, tuple[str, dict[str, str]]], dict[str, list[tuple[str, dict[str, str]]]], set[str]]:
    """لود پیش‌بینی‌ها از پوشه‌ی JSONها یا یک فایل خروجی تجمیعی (دارای results)."""
    exact: dict[str, tuple[str, dict[str, str]]] = {}
    base_map: dict[str, list[tuple[str, dict[str, str]]]] = {}
    failed: set[str] = set()

    if pred_path.is_file():
        payload = json.loads(pred_path.read_text(encoding="utf-8"))
        items = payload.get("results") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            raise ValueError(f"فرمت فایل پیش‌بینی پشتیبانی نمی‌شود (results پیدا نشد): {pred_path}")
        for item in items:
            if not isinstance(item, dict):
                continue
            fname = str(item.get("filename") or "")
            if not fname:
                continue
            stem = Path(fname).stem
            slug_stem = _slug(fname)
            if item.get("status") not in (None, "success"):
                failed.add(stem)
                failed.add(slug_stem)
                continue
            raw_card = item.get("card") or (item.get("api_response") or {}).get("card")
            if not isinstance(raw_card, dict):
                failed.add(stem)
                failed.add(slug_stem)
                continue
            entry = (fname, _normalize_card(raw_card))
            exact[stem] = entry
            exact.setdefault(slug_stem, entry)
        return exact, base_map, failed

    for p in sorted(pred_path.glob("*.json")):
        card = _load_json(p)
        entry = (p.name, card)
        exact[p.stem] = entry
        stripped = _TS_SUFFIX_RE.sub("", p.stem)
        base_map.setdefault(stripped, []).append(entry)
    return exact, base_map, failed


def _find_pred(
    gt_path: Path,
    exact: dict[str, tuple[str, dict[str, str]]],
    base_map: dict[str, list[tuple[str, dict[str, str]]]],
) -> tuple[str, dict[str, str]] | None:
    stem = gt_path.stem
    slug_stem = _slug(gt_path.name)
    for key in (stem, slug_stem):
        if key in exact:
            return exact[key]
    for key in (stem, slug_stem):
        candidates = base_map.get(key)
        if candidates:
            return candidates[-1]
    return None


def evaluate(gt_dir: Path, pred_path: Path) -> dict:
    gt_files = sorted(gt_dir.glob("*.json"))
    if not gt_files:
        raise FileNotFoundError(f"هیچ فایل JSON در مسیر Ground Truth پیدا نشد: {gt_dir}")

    exact_idx, base_idx, failed_set = _load_pred_source(pred_path)

    missing_gt: list[str] = []
    failed_gt: list[str] = []
    errors_detail: list[dict] = []

    field_stats = {
        f: {
            "count": 0,
            "strict_match": 0,
            "norm_match": 0,
            "char_edits": 0,
            "char_len": 0,
            "word_edits": 0,
            "word_len": 0,
            "sim_sum": 0.0,
        }
        for f in FIELDS
    }

    matched_cards = 0
    card_strict_match = 0
    card_norm_match = 0

    for gt_path in gt_files:
        found = _find_pred(gt_path, exact_idx, base_idx)
        if found is None:
            if gt_path.stem in failed_set or _slug(gt_path.name) in failed_set:
                failed_gt.append(gt_path.name)
            else:
                missing_gt.append(gt_path.name)
            continue

        pred_name, pred_card = found
        gt_card = _load_json(gt_path)
        matched_cards += 1

        all_strict = True
        all_norm = True
        card_mismatches: dict[str, dict[str, str]] = {}

        for field in FIELDS:
            gt_raw = gt_card[field]
            pred_raw = pred_card[field]
            gt_norm = normalize_text(gt_raw)
            pred_norm = normalize_text(pred_raw)

            st = field_stats[field]
            st["count"] += 1

            if gt_raw == pred_raw:
                st["strict_match"] += 1
            else:
                all_strict = False

            if gt_norm == pred_norm:
                st["norm_match"] += 1
            else:
                all_norm = False
                card_mismatches[field] = {"gt": gt_raw, "pred": pred_raw}

            c_edits = levenshtein(gt_norm, pred_norm)
            c_len = len(gt_norm)
            st["char_edits"] += c_edits
            st["char_len"] += c_len

            gt_words = gt_norm.split()
            pred_words = pred_norm.split()
            st["word_edits"] += levenshtein(gt_words, pred_words)
            st["word_len"] += len(gt_words)

            denom = max(len(gt_norm), len(pred_norm), 1)
            sim = 1.0 - (c_edits / denom) if (gt_norm or pred_norm) else 1.0
            st["sim_sum"] += max(0.0, sim)

        if all_strict:
            card_strict_match += 1
        if all_norm:
            card_norm_match += 1
        if card_mismatches:
            errors_detail.append(
                {
                    "gt_file": gt_path.name,
                    "pred_file": pred_name,
                    "mismatches": card_mismatches,
                }
            )

    total_fields = sum(s["count"] for s in field_stats.values())
    total_strict = sum(s["strict_match"] for s in field_stats.values())
    total_norm = sum(s["norm_match"] for s in field_stats.values())
    total_c_edits = sum(s["char_edits"] for s in field_stats.values())
    total_c_len = sum(s["char_len"] for s in field_stats.values())
    total_w_edits = sum(s["word_edits"] for s in field_stats.values())
    total_w_len = sum(s["word_len"] for s in field_stats.values())
    total_sim = sum(s["sim_sum"] for s in field_stats.values())

    per_field = {}
    for f, st in field_stats.items():
        n = st["count"] or 1
        cer = (st["char_edits"] / st["char_len"]) if st["char_len"] else 0.0
        wer = (st["word_edits"] / st["word_len"]) if st["word_len"] else 0.0
        per_field[f] = {
            "count": st["count"],
            "strict_acc": round(st["strict_match"] / n * 100, 2),
            "norm_acc": round(st["norm_match"] / n * 100, 2),
            "cer": round(cer * 100, 2),
            "char_acc": round((1.0 - cer) * 100, 2),
            "wer": round(wer * 100, 2),
            "word_acc": round((1.0 - wer) * 100, 2),
            "avg_similarity": round(st["sim_sum"] / n * 100, 2),
        }

    overall_cer = (total_c_edits / total_c_len) if total_c_len else 0.0
    overall_wer = (total_w_edits / total_w_len) if total_w_len else 0.0
    mc = matched_cards or 1
    tf = total_fields or 1

    return {
        "gt_dir": str(gt_dir),
        "pred_source": str(pred_path),
        "gt_total": len(gt_files),
        "matched_cards": matched_cards,
        "failed_predictions": failed_gt,
        "missing_predictions": missing_gt,
        "overall": {
            "card_exact_strict": round(card_strict_match / mc * 100, 2),
            "card_exact_norm": round(card_norm_match / mc * 100, 2),
            "field_acc_strict": round(total_strict / tf * 100, 2),
            "field_acc_norm": round(total_norm / tf * 100, 2),
            "cer": round(overall_cer * 100, 2),
            "char_acc": round((1.0 - overall_cer) * 100, 2),
            "wer": round(overall_wer * 100, 2),
            "word_acc": round((1.0 - overall_wer) * 100, 2),
            "avg_similarity": round(total_sim / tf * 100, 2),
        },
        "per_field": per_field,
        "mismatches": errors_detail,
    }


def _print_summary(report: dict) -> None:
    ov = report["overall"]
    print("=== خلاصه ارزیابی OCR ===")
    print(f"  تعداد فایل‌های GT     : {report['gt_total']}")
    print(f"  تعداد کارت‌های تطبیقی : {report['matched_cards']}")
    print(f"  فایل‌های ناموفق (API)  : {len(report['failed_predictions'])}")
    print(f"  فایل‌های بدون خروجی   : {len(report['missing_predictions'])}")
    print()
    print(f"  دقت کل کارت (Strict)     : {ov['card_exact_strict']:6.2f}%")
    print(f"  دقت کل کارت (Normalized) : {ov['card_exact_norm']:6.2f}%")
    print(f"  دقت فیلدها (Strict)      : {ov['field_acc_strict']:6.2f}%")
    print(f"  دقت فیلدها (Normalized)  : {ov['field_acc_norm']:6.2f}%")
    print(f"  CER (نرخ خطای کاراکتر)    : {ov['cer']:6.2f}%  (Char Acc: {ov['char_acc']:.2f}%)")
    print(f"  WER (نرخ خطای کلمه)       : {ov['wer']:6.2f}%  (Word Acc: {ov['word_acc']:.2f}%)")
    print(f"  میانگین شباهت (Levenshtein): {ov['avg_similarity']:6.2f}%")
    print("\n=== دقت به‌تفکیک فیلد (درصد) ===")
    print(f"{'فیلد':<16} {'Strict':>8} {'Norm':>8} {'CER':>8} {'WER':>8} {'Sim':>8}")
    print("-" * 62)
    for field, m in report["per_field"].items():
        print(
            f"{field:<16} {m['strict_acc']:>7.2f}% {m['norm_acc']:>7.2f}% "
            f"{m['cer']:>7.2f}% {m['wer']:>7.2f}% {m['avg_similarity']:>7.2f}%"
        )


def _write_csv(path: Path, mismatches: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gt_file", "pred_file", "field", "ground_truth", "prediction"])
        for item in mismatches:
            for field, vals in item["mismatches"].items():
                writer.writerow([item["gt_file"], item["pred_file"], field, vals["gt"], vals["pred"]])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="محاسبه معیارهای دقت OCR کارت ملی")
    parser.add_argument("--gt", type=Path, required=True, help="پوشه‌ی فایل‌های JSON مرجع (Ground Truth)")
    parser.add_argument(
        "--pred",
        type=Path,
        default=settings.OUTPUTS_DIR,
        help=f"پوشه‌ی خروجی‌ها یا فایل JSON تجمیعی results (پیش‌فرض {settings.OUTPUTS_DIR})",
    )
    parser.add_argument("--report", type=Path, default=None, help="ذخیره‌ی گزارش کامل به فرمت JSON")
    parser.add_argument("--csv", type=Path, default=None, help="ذخیره‌ی فهرست خطاهای فیلدها در فایل CSV")
    args = parser.parse_args(argv)

    report = evaluate(args.gt, args.pred)
    _print_summary(report)

    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nگزارش JSON ذخیره شد: {args.report}")
    if args.csv:
        _write_csv(args.csv, report["mismatches"])
        print(f"فایل خطاهای CSV ذخیره شد: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
