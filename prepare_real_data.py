import os
import sys
import json
import argparse
from PIL import Image, ImageDraw, ImageFont
import config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from prepare_dataset import (
    VALID_IMG_EXTS,
    extract_clean_stem,
    build_images_lookup,
    get_all_json_files,
    find_matched_image,
    resolve_dataset_paths,
)

# Standard Persian field mapping to YOLO detector classes
FIELD_SYNONYMS = {
    "FirstName": [
        "نام", "نامکوچک", "نامکوچک:", "نام:", "firstname", "first_name", "first name", "name"
    ],
    "LastName": [
        "نامخانوادگی", "نام‌خانوادگی", "شهرت", "شهرت:", "فامیلی", "فامیل", "نامخانوادگی:", "lastname", "last_name", "last name", "family"
    ],
    "FatherName": [
        "نامپدر", "نام‌پدر", "پدر", "پدر:", "نامپدر:", "fathername", "father_name", "father name", "father"
    ],
    "ID_Number": [
        "شمارهملی", "شماره‌ملی", "کدملی", "کد_ملی", "شمارهشناسنامه", "کدملی:", "شمارهملی:", "idnumber", "id", "national_id", "national_code", "melicode"
    ],
    "BirthDate": [
        "تاریختولد", "تاریخ‌تولد", "تولد", "تاریخولادت", "تاریخولادت:", "تاریختولد:", "birthdate", "birth_date", "birth"
    ],
    "Endvalidate": [
        "پایاناعتبار", "پایان‌اعتبار", "تاریخاعتبار", "اعتبار", "انقضا", "تاریخانقضا", "اعتبار:", "پایاناعتبار:", "endvalidate", "expiry", "expiration"
    ]
}

def clean_key(key_str: str) -> str:
    """Normalizes Persian/English keys for robust comparison."""
    if not key_str:
        return ""
    k = str(key_str).strip()
    k = k.replace("\u200c", "").replace("\u200e", "").replace("\u200f", "")
    k = k.replace(" ", "").replace("_", "").replace("-", "").replace(":", "")
    k = k.replace("ي", "ی").replace("ك", "ک")
    return k.lower()

def get_field_value_from_json(json_data: dict, class_name: str) -> str:
    """
    Extracts the ground-truth text corresponding to a YOLO class name
    from either flat dictionary or nested list JSON structure.
    """
    synonyms = [clean_key(s) for s in FIELD_SYNONYMS.get(class_name, [])]
    synonyms.append(clean_key(class_name))

    # 1. Flat dictionary (e.g. {"نام": "علی", "شماره ملی": "1234567890"})
    if isinstance(json_data, dict):
        for k, v in json_data.items():
            if clean_key(k) in synonyms:
                if v is not None:
                    val = str(v).strip()
                    if val and val.lower() not in ("none", "null"):
                        return val

        # 2. Nested "fields" list (e.g. {"fields": [{"name": "FirstName", "value": "علی"}]})
        fields_list = json_data.get("fields")
        if isinstance(fields_list, list):
            for item in fields_list:
                if isinstance(item, dict):
                    f_name = clean_key(item.get("name", ""))
                    if f_name in synonyms:
                        val = item.get("value")
                        if val is not None:
                            val = str(val).strip()
                            if val and val.lower() not in ("none", "null"):
                                return val

    return ""

def process_real_data_with_yolo(
    data_dir: str = None,
    labels_dir: str = None,
    images_dir: str = None,
    detector_weights: str = None,
    conf_threshold: float = 0.30,
    output_crops_dir: str = "data/real_crops",
    output_label_file: str = "data/real_val.txt",
    save_visuals: bool = False,
    device: str = None
):
    """
    Automatically detects fields on full real card photos using YOLO,
    crops each field, and matches it with its ground-truth text from flat JSON labels.
    Generates a ready-to-use OCR validation dataset (data/real_val.txt).
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n[!] Error: 'ultralytics' is not installed.")
        print("    Please install it using: pip install ultralytics")
        return

    if detector_weights is None:
        detector_weights = os.path.join(config.CHECKPOINTS_DIR, "best_field_detector.pt")

    detector_weights = os.path.abspath(detector_weights)
    if not os.path.isfile(detector_weights):
        print(f"\n[!] Error: YOLO field detector weights not found at: {detector_weights}")
        print("    Please train the detector first using: python train_detector.py")
        return

    labels_dir, images_dir = resolve_dataset_paths(data_dir, labels_dir, images_dir)
    output_crops_dir = os.path.abspath(output_crops_dir)
    output_label_file = os.path.abspath(output_label_file)
    visuals_dir = os.path.join(os.path.dirname(output_crops_dir), "real_visuals") if save_visuals else None

    os.makedirs(output_crops_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_label_file), exist_ok=True)
    if visuals_dir:
        os.makedirs(visuals_dir, exist_ok=True)

    print("=" * 70)
    print("  Real National ID Card Preparation (YOLO Auto-Detection & Pairing)")
    print("=" * 70)
    print(f"[*] Detector Weights : {detector_weights}")
    print(f"[*] Labels Directory : {labels_dir}")
    print(f"[*] Images Directory : {images_dir}")
    print(f"[*] Output Crops Dir : {output_crops_dir}")
    print(f"[*] Output Val File  : {output_label_file}")
    print(f"[*] Confidence Thresh: {conf_threshold}")

    # Load YOLO Detector
    print(f"\n[*] Loading YOLO Field Detector...")
    detector = YOLO(detector_weights)
    print("[+] YOLO Detector loaded successfully.")

    # Index images
    print("\n[*] Scanning and indexing images...")
    images_lookup, all_images = build_images_lookup(images_dir)
    print(f"    -> Found {len(all_images)} card images.")

    if not all_images:
        print(f"[!] Error: No image files found in {images_dir}")
        return

    # Collect JSON files
    json_files = get_all_json_files(labels_dir)
    print(f"    -> Found {len(json_files)} JSON label files.")

    if not json_files:
        print(f"[!] Error: No JSON label files found in {labels_dir}")
        return

    print("\n[*] Running YOLO detection on real cards and pairing with ground-truth...")
    print("-" * 70)

    samples = []
    crop_counter = 0
    matched_cards = 0
    skipped_cards = 0
    field_counts = {}

    for j_path in json_files:
        try:
            with open(j_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)
        except Exception as e:
            print(f"[!] Error reading JSON {os.path.basename(j_path)}: {e}")
            continue

        img_path = find_matched_image(j_path, json_data, images_lookup, images_dir)
        if not img_path or not os.path.isfile(img_path):
            skipped_cards += 1
            continue

        matched_cards += 1
        card_stem = extract_clean_stem(os.path.basename(img_path))

        try:
            with Image.open(img_path) as full_img:
                full_img = full_img.convert("RGB")
                img_w, img_h = full_img.size

                # Run YOLO prediction
                results = detector.predict(
                    source=img_path,
                    conf=conf_threshold,
                    device=device,
                    verbose=False
                )

                if not results or len(results[0].boxes) == 0:
                    continue

                res = results[0]
                names_dict = res.names

                # Group detected boxes by class name, keeping highest confidence per class
                best_boxes = {}
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    cls_name = names_dict.get(cls_id, f"field_{cls_id}")
                    xyxy = [int(v) for v in box.xyxy[0].tolist()]

                    # If duplicate class detected on card, keep higher confidence box
                    if cls_name not in best_boxes or conf > best_boxes[cls_name]["conf"]:
                        best_boxes[cls_name] = {
                            "box": xyxy,
                            "conf": conf
                        }

                visual_img = full_img.copy() if save_visuals else None
                visual_draw = ImageDraw.Draw(visual_img) if visual_img else None

                # Crop each detected field and pair with ground truth
                for cls_name, info in best_boxes.items():
                    # Skip photo of cardholder
                    if cls_name.lower() in ("image", "photo", "face", "avatar"):
                        continue

                    gt_value = get_field_value_from_json(json_data, cls_name)
                    if not gt_value:
                        continue

                    xmin, ymin, xmax, ymax = info["box"]
                    bw = xmax - xmin
                    bh = ymax - ymin

                    # Small adaptive padding (3% width, 5% height)
                    pad_x = int(bw * 0.03)
                    pad_y = int(bh * 0.05)
                    crop_xmin = max(0, xmin - pad_x)
                    crop_ymin = max(0, ymin - pad_y)
                    crop_xmax = min(img_w, xmax + pad_x)
                    crop_ymax = min(img_h, ymax + pad_y)

                    if crop_xmax <= crop_xmin or crop_ymax <= crop_ymin:
                        continue

                    crop_img = full_img.crop((crop_xmin, crop_ymin, crop_xmax, crop_ymax))

                    crop_filename = f"real_crop_{crop_counter:06d}_{cls_name}_{card_stem}.png"
                    crop_filepath = os.path.join(output_crops_dir, crop_filename)
                    crop_img.save(crop_filepath)

                    samples.append((crop_filepath, gt_value))
                    crop_counter += 1
                    field_counts[cls_name] = field_counts.get(cls_name, 0) + 1

                    if visual_draw:
                        visual_draw.rectangle([crop_xmin, crop_ymin, crop_xmax, crop_ymax], outline="green", width=3)
                        visual_draw.text((crop_xmin, max(0, crop_ymin - 20)), f"{cls_name}: {gt_value}", fill="red")

                if save_visuals and visual_img:
                    vis_path = os.path.join(visuals_dir, f"vis_{card_stem}.jpg")
                    visual_img.save(vis_path)

        except Exception as e:
            print(f"[!] Error processing card {os.path.basename(img_path)}: {e}")

    # Write output real validation file
    with open(output_label_file, "w", encoding="utf-8") as out_f:
        for p, label in samples:
            out_f.write(f"{p}\t{label}\n")

    print("-" * 70)
    print("\n[+] Real Dataset Processing Summary:")
    print(f"    - Matched Card Photos      : {matched_cards}")
    print(f"    - Total Fields Extracted   : {len(samples)}")
    print(f"    - Saved Real Validation To : {output_label_file}")
    print(f"    - Saved Real Crops Dir     : {output_crops_dir}")
    print("\n[*] Field Breakdown:")
    for f_name, count in sorted(field_counts.items()):
        print(f"    - {f_name:<16}: {count} crops")
    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop Real Iranian ID Card Fields using YOLO and pair with flat JSON labels")
    parser.add_argument("--data_dir", type=str, default=None, help="Root folder containing real images and JSON labels")
    parser.add_argument("--labels_dir", type=str, default=None, help="Direct path to labels folder")
    parser.add_argument("--images_dir", type=str, default=None, help="Direct path to images folder")
    parser.add_argument("--detector", type=str, default=None, help="Path to best_field_detector.pt")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold for YOLO (default: 0.30)")
    parser.add_argument("--output_crops", type=str, default="data/real_crops", help="Output directory for cropped images")
    parser.add_argument("--output_label", type=str, default="data/real_val.txt", help="Output label text file (default: data/real_val.txt)")
    parser.add_argument("--save_visuals", action="store_true", help="Save visual images with plotted boxes in data/real_visuals")
    parser.add_argument("--device", type=str, default=None, help="Compute device ('cpu', '0', etc.)")
    args = parser.parse_args()

    if not args.data_dir and not args.labels_dir:
        parser.error("Please specify --data_dir (or --labels_dir and --images_dir)")

    process_real_data_with_yolo(
        data_dir=args.data_dir,
        labels_dir=args.labels_dir,
        images_dir=args.images_dir,
        detector_weights=args.detector,
        conf_threshold=args.conf,
        output_crops_dir=args.output_crops,
        output_label_file=args.output_label,
        save_visuals=args.save_visuals,
        device=args.device
    )
