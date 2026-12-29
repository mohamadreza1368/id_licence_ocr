import os
import re
import sys
import time
import random
import datetime
import argparse
import socket
import urllib.parse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from functools import partial
from tqdm import tqdm

# Configure environment and encoding
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import config
from tokenizer import CTCLabelConverter
from dataset import PersianOCRDataset, ocr_collate_fn
from model import build_ocr_model

CARD_FIELD_ORDER = ["ID_Number", "FirstName", "LastName", "BirthDate", "FatherName", "Endvalidate"]

def _extract_card_and_field(img_path: str):
    """
    Extracts (card_id, field_name) from crop filename conventions:
      - synth_c00012_000072_ID_Number.png -> ('c00012', 'ID_Number')
      - real_crop_000012_ID_Number_card42.png -> ('card42', 'ID_Number')
      - crop_000004_ID_Number.png -> (None, 'ID_Number')
    """
    name = os.path.splitext(os.path.basename(img_path))[0]
    m_synth = re.match(r"^synth_(c\d+)_\d+_(.+)$", name)
    if m_synth:
        return m_synth.group(1), m_synth.group(2)

    m_real = re.match(r"^real_crop_\d+_([A-Za-z_]+?)_(.+)$", name)
    if m_real:
        return m_real.group(2), m_real.group(1)

    for fld in CARD_FIELD_ORDER:
        if fld.lower() in name.lower():
            return None, fld
    return None, "Field"


def print_sample_card_predictions(dataset, preds, gts, converter, title: str, fallback_count: int = 6):
    """
    Selects a RANDOM card from the validation dataset and prints ALL of its fields.
    If filenames don't encode a card ID, prints `fallback_count` random samples.
    """
    total = min(len(preds), len(gts), len(dataset.samples))
    if total == 0:
        return

    card_groups = {}
    for idx in range(total):
        img_path = dataset.samples[idx][0]
        card_id, field_name = _extract_card_and_field(img_path)
        if card_id is not None:
            card_groups.setdefault(card_id, []).append((idx, field_name))

    # Prefer full cards (all 6 fields), otherwise any grouped card
    full_cards = [cid for cid, items in card_groups.items() if len(items) >= len(CARD_FIELD_ORDER)]
    chosen_pool = full_cards if full_cards else list(card_groups.keys())

    if chosen_pool:
        chosen_cid = random.choice(chosen_pool)
        items = card_groups[chosen_cid]
        order_map = {f: i for i, f in enumerate(CARD_FIELD_ORDER)}
        items.sort(key=lambda pair: order_map.get(pair[1], 99))

        print(f"   {title} [Random Card: {chosen_cid} | {len(items)} fields]:")
        for idx, field_name in items:
            norm_gt = converter.normalize(gts[idx])
            norm_pred = converter.normalize(preds[idx])
            matched_tag = "[MATCH]" if norm_gt == norm_pred else "[DIFF] "
            print(f"     {field_name:<12} {matched_tag} GT: '{norm_gt}' | Pred: '{norm_pred}'")
    else:
        chosen_idxs = random.sample(range(total), k=min(fallback_count, total))
        print(f"   {title} [{len(chosen_idxs)} random samples]:")
        for num, idx in enumerate(chosen_idxs, 1):
            _, field_name = _extract_card_and_field(dataset.samples[idx][0])
            norm_gt = converter.normalize(gts[idx])
            norm_pred = converter.normalize(preds[idx])
            matched_tag = "[MATCH]" if norm_gt == norm_pred else "[DIFF] "
            print(f"     #{num:02d} {field_name:<12} {matched_tag} GT: '{norm_gt}' | Pred: '{norm_pred}'")


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Computes character-level Levenshtein edit distance between two strings.
    """
    if s1 == s2:
        return 0
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)

    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        curr = [i]
        for j, c2 in enumerate(s2, 1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]

def compute_accuracy(preds, targets, converter: CTCLabelConverter = None):
    """
    Computes exact match sequence accuracy and edit-distance character accuracy (1 - CER).
    If converter is provided, both predictions and ground-truth labels are normalized first.
    """
    exact_matches = 0
    total_samples = len(preds)

    total_chars = 0
    total_edit_dist = 0

    for pred, gt in zip(preds, targets):
        if converter is not None:
            pred = converter.normalize(pred)
            gt = converter.normalize(gt)

        if pred == gt:
            exact_matches += 1

        total_edit_dist += levenshtein_distance(pred, gt)
        total_chars += max(len(gt), len(pred), 1)

    seq_acc = exact_matches / max(total_samples, 1)
    char_acc = max(0.0, 1.0 - (total_edit_dist / max(total_chars, 1)))
    return seq_acc, char_acc

def evaluate(model, val_loader, converter, criterion, device, epoch=None, total_epochs=None, desc=None):
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_targets = []

    is_tty = sys.stdout.isatty()
    if desc is None:
        desc = f"Epoch [{epoch:02d}/{total_epochs:02d}] Evaluating" if epoch and total_epochs else "Evaluating"
    val_pbar = tqdm(
        val_loader,
        desc=desc,
        unit="batch",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2 if is_tty else 5.0
    )

    with torch.no_grad():
        for images, targets, input_lengths, target_lengths, raw_labels in val_pbar:
            images = images.to(device)
            targets = targets.to(device)

            log_probs = model(images)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if not torch.isnan(loss) and not torch.isinf(loss):
                val_loss += loss.item()

            preds_indices = log_probs.permute(1, 0, 2).argmax(dim=2).cpu().numpy()
            decoded_texts = converter.decode_greedy(preds_indices)

            all_preds.extend(decoded_texts)
            all_targets.extend(raw_labels)

            val_pbar.set_postfix({"eval_loss": f"{loss.item():.4f}"})

    avg_loss = val_loss / max(len(val_loader), 1)
    seq_acc, char_acc = compute_accuracy(all_preds, all_targets, converter=converter)
    return avg_loss, seq_acc, char_acc, all_preds, all_targets

def check_server_reachable(uri: str, timeout: float = 2.0) -> bool:
    """
    Quick non-blocking socket check to see if remote MLflow server is reachable.
    """
    try:
        if not uri.startswith("http://") and not uri.startswith("https://"):
            uri = f"http://{uri}"
        parsed = urllib.parse.urlparse(uri)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect((host, port))
        s.close()
        return True
    except Exception:
        return False

def init_mlflow_tracker(tracking_uri: str, experiment_name: str, run_name: str = None):
    """
    Safely initializes MLflow tracking with the remote server.
    Returns (mlflow_module, active_run) or (None, None) if unavailable.
    """
    if not tracking_uri.startswith("http://") and not tracking_uri.startswith("https://"):
        tracking_uri = f"http://{tracking_uri}"

    print(f"[*] Checking MLflow server at: {tracking_uri} ...")
    if not check_server_reachable(tracking_uri, timeout=2.0):
        print(f"[!] Note: Server at {tracking_uri} is not reachable right now.")
        print("    --> Training will run locally without remote MLflow logging.")
        return None, None

    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        if not run_name:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"mobile_ocr_{timestamp}"

        active_run = mlflow.start_run(run_name=run_name)
        print(f"[+] Connected to MLflow Tracking Server successfully!")
        print(f"    - Server URI : {tracking_uri}")
        print(f"    - Experiment : {experiment_name}")
        print(f"    - Run Name   : {active_run.info.run_name}")
        return mlflow, active_run
    except ImportError:
        print("[!] Warning: 'mlflow' package is not installed. Continuing locally.")
        return None, None
    except Exception as e:
        print(f"[!] Warning: Could not initialize MLflow run: {e}")
        print("    --> Training will proceed locally.")
        return None, None

def train(
    epochs: int = config.NUM_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    use_mlflow: bool = config.MLFLOW_ENABLE,
    mlflow_uri: str = config.MLFLOW_TRACKING_URI,
    experiment_name: str = config.MLFLOW_EXPERIMENT_NAME,
    run_name: str = None,
    val_interval: int = 1,
    real_val_file: str = config.REAL_VAL_FILE,
    real_val_interval: int = config.REAL_VAL_INTERVAL,
    scheduler_type: str = "auto",
    arch: str = "strong"
):
    os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)
    device = torch.device(config.DEVICE)
    print("=" * 70)
    print("  Iranian National ID Card OCR - Mobile-Ready Training")
    print("=" * 70)
    print(f"[*] Compute Device     : {device} ({'GPU Acceleration' if device.type == 'cuda' else 'CPU Mode'})")
    print(f"[*] Hyperparameters    : Epochs={epochs} | BatchSize={batch_size} | LearningRate={lr}")

    # Datasets
    print("\n[*] Loading dataset files...")
    train_dataset = PersianOCRDataset(config.TRAIN_LABEL_FILE, is_train=True)
    val_dataset = PersianOCRDataset(config.VAL_LABEL_FILE, is_train=False)

    if len(train_dataset) == 0:
        print("\n[!] Error: Train dataset is empty!")
        print("    Please run: python prepare_dataset.py --data_dir \"path/to/dataset\" first.")
        return

    if len(val_dataset) == 0:
        print("[*] Note: Validation set is empty, using training set for evaluation metrics.")
        val_dataset = train_dataset

    converter = CTCLabelConverter(config.ALL_CHARS)
    collate = partial(ocr_collate_fn, converter=converter)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0
    )

    # Real Validation Dataset (Original Card Data for Real Benchmarking every N epochs)
    real_val_dataset = None
    real_val_loader = None
    if real_val_file and os.path.exists(real_val_file):
        real_val_dataset = PersianOCRDataset(real_val_file, is_train=False)
        if len(real_val_dataset) > 0:
            real_val_loader = DataLoader(
                real_val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate,
                num_workers=0
            )
            print(f"[+] Real Validation Benchmark: Loaded {len(real_val_dataset):,} real samples from '{os.path.basename(real_val_file)}'")
            print(f"    --> Real validation benchmark will execute every {real_val_interval} epochs to re-evaluate weights.")
    else:
        if real_val_file:
            print(f"[*] Note: Real validation file not found at '{real_val_file}'.")
            print(f"    To run real validation every {real_val_interval} epochs, prepare '{real_val_file}' or pass --real_val_file.")

    print(f"[*] Total Train Samples: {len(train_dataset):,} ({len(train_loader)} batches)")
    print(f"[*] Total Val Samples  : {len(val_dataset):,} ({len(val_loader)} batches)")
    if real_val_dataset:
        print(f"[*] Total Real Val     : {len(real_val_dataset):,} samples (Benchmark interval: every {real_val_interval} epochs)")
    print(f"[*] Vocabulary Size    : {converter.num_classes} characters (including CTC blank)")

    # Initialize model
    model = build_ocr_model(num_classes=converter.num_classes, arch=arch).to(device)
    model_name = model.__class__.__name__
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = total_params * 4 / (1024 * 1024)
    print(f"[*] Model Architecture : {model_name} [arch={arch}] (~{model_size_mb:.2f} MB FP32, {total_params:,} parameters)")

    criterion = nn.CTCLoss(blank=converter.blank_idx, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)

    if scheduler_type == "auto":
        effective_scheduler = "plateau" if real_val_loader is not None else "cosine"
    else:
        effective_scheduler = scheduler_type

    if effective_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )
        print("[*] LR Scheduler       : ReduceLROnPlateau (guided by real/val char accuracy)")
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        print("[*] LR Scheduler       : CosineAnnealingLR")

    # Initialize MLflow
    mlflow_module = None
    if use_mlflow:
        print("")
        mlflow_module, _ = init_mlflow_tracker(
            tracking_uri=mlflow_uri,
            experiment_name=experiment_name,
            run_name=run_name
        )
        if mlflow_module:
            try:
                mlflow_module.log_params({
                    "model_architecture": model_name,
                    "arch": arch,
                    "model_params": total_params,
                    "model_size_mb": round(model_size_mb, 2),
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "initial_learning_rate": lr,
                    "weight_decay": config.WEIGHT_DECAY,
                    "img_height": config.IMG_HEIGHT,
                    "min_width": config.MIN_WIDTH,
                    "max_width": config.MAX_WIDTH,
                    "device": str(device),
                    "vocab_size": converter.num_classes,
                    "train_samples": len(train_dataset),
                    "val_samples": len(val_dataset),
                    "real_val_samples": len(real_val_dataset) if real_val_dataset else 0,
                    "real_val_interval": real_val_interval,
                    "optimizer": "AdamW",
                    "scheduler": effective_scheduler
                })
            except Exception as e:
                print(f"[!] Warning: Could not log parameters to MLflow: {e}")

    best_val_acc = -1.0
    best_char_acc = -1.0
    best_real_acc = -1.0
    best_real_char_acc = -1.0
    best_real_loss = float("inf")

    best_model_path = os.path.join(config.CHECKPOINTS_DIR, "best_mobile_ocr.pth")
    best_real_model_path = os.path.join(config.CHECKPOINTS_DIR, "best_real_ocr.pth")
    best_synth_model_path = os.path.join(config.CHECKPOINTS_DIR, "best_synthetic_ocr.pth")
    last_sample_preds = []
    last_sample_gts = []

    print("\n" + "=" * 70)
    print("  Starting Training Loop")
    print("=" * 70)

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0

        current_lr = optimizer.param_groups[0]["lr"]

        is_tty = sys.stdout.isatty()
        train_pbar = tqdm(
            train_loader,
            desc=f"Epoch [{epoch:02d}/{epochs:02d}] Training",
            unit="batch",
            leave=True,
            dynamic_ncols=True,
            mininterval=0.2 if is_tty else 5.0
        )

        for batch_idx, (images, targets, input_lengths, target_lengths, _) in enumerate(train_pbar):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            log_probs = model(images)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item()
            running_avg = train_loss / (batch_idx + 1)

            train_pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "avg_loss": f"{running_avg:.4f}",
                "lr": f"{current_lr:.6f}"
            })

        if effective_scheduler == "cosine":
            scheduler.step()
        train_loss = train_loss / max(len(train_loader), 1)
        elapsed = time.time() - epoch_start

        # Check if regular synthetic validation should run
        should_run_synth_val = (val_loader is not None) and (epoch % val_interval == 0 or epoch == epochs)
        val_loss, seq_acc, char_acc = 0.0, 0.0, 0.0
        sample_preds, sample_gts = [], []

        if should_run_synth_val:
            val_loss, seq_acc, char_acc, sample_preds, sample_gts = evaluate(
                model=model,
                val_loader=val_loader,
                converter=converter,
                criterion=criterion,
                device=device,
                epoch=epoch,
                total_epochs=epochs
            )
            last_sample_preds = sample_preds
            last_sample_gts = sample_gts

        # Print structured Epoch Summary
        synth_val_info = f" | Synth Val Loss: {val_loss:.4f} | Synth Seq Acc: {seq_acc * 100:.2f}%" if should_run_synth_val else ""
        print(f"\n>> Epoch [{epoch:02d}/{epochs:02d}] Summary ({elapsed:.1f}s): Train Loss: {train_loss:.4f}{synth_val_info}")

        # Show all fields of a random card from synthetic val
        if should_run_synth_val and len(sample_preds) > 0:
            print_sample_card_predictions(
                val_dataset, sample_preds, sample_gts, converter,
                title="Sample Synthetic Card Output"
            )

        # MLflow regular epoch metrics logging
        if mlflow_module:
            try:
                metrics_dict = {
                    "train_loss": train_loss,
                    "learning_rate": current_lr,
                    "epoch_duration_sec": elapsed
                }
                if should_run_synth_val:
                    metrics_dict.update({
                        "val_loss": val_loss,
                        "val_seq_acc": seq_acc,
                        "val_char_acc": char_acc
                    })
                mlflow_module.log_metrics(metrics_dict, step=epoch)
            except Exception as e:
                print(f"[!] Warning: Failed to log epoch {epoch} to MLflow: {e}")

        # Save synthetic checkpoint if real_val_loader is not active
        if should_run_synth_val and (
            seq_acc > best_val_acc
            or (seq_acc == best_val_acc and char_acc >= best_char_acc)
        ):
            best_val_acc = seq_acc
            best_char_acc = char_acc
            save_path = best_synth_model_path if real_val_loader else best_model_path
            torch.save({
                'epoch': epoch,
                'arch': arch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': seq_acc,
                'char_acc': char_acc,
                'vocab': converter.character,
                'is_synthetic': True
            }, save_path)
            if not real_val_loader:
                print(f"   --> [NEW BEST] Checkpoint saved: {save_path} (Acc: {best_val_acc * 100:.2f}%)")

        # ======================================================================
        # Real Data Validation Benchmark (Runs every real_val_interval epochs)
        # ======================================================================
        should_run_real_val = (real_val_loader is not None) and (epoch % real_val_interval == 0 or epoch == epochs)
        if should_run_real_val:
            print("\n" + "=" * 70)
            print(f"  [★] REAL DATA VALIDATION BENCHMARK (ارزیابی داده‌های واقعی) - Epoch [{epoch:02d}/{epochs:02d}]")
            print("=" * 70)

            real_loss, real_seq_acc, real_char_acc, real_preds, real_gts = evaluate(
                model=model,
                val_loader=real_val_loader,
                converter=converter,
                criterion=criterion,
                device=device,
                epoch=epoch,
                total_epochs=epochs,
                desc=f"Epoch [{epoch:02d}/{epochs:02d}] Real Validation"
            )

            print(f"   Real Samples Evaluated : {len(real_val_dataset):,}")
            print(f"   Real CTC Loss          : {real_loss:.4f} (Best: {best_real_loss if best_real_loss < float('inf') else 0.0:.4f})")
            print(f"   Real Seq Accuracy (Exact Match): {real_seq_acc * 100:.2f}% (Previous Best: {max(best_real_acc, 0.0) * 100:.2f}%)")
            print(f"   Real Character Accuracy (1-CER): {real_char_acc * 100:.2f}% (Previous Best: {max(best_real_char_acc, 0.0) * 100:.2f}%)")
            print("   " + "-" * 66)
            print_sample_card_predictions(
                real_val_dataset, real_preds, real_gts, converter,
                title="Real Data Card Inspection (نمونه کارت واقعی تصادفی)"
            )
            print("=" * 70)

            # Update saved weights strictly when real validation metric improves
            is_improved = (
                (real_seq_acc > best_real_acc)
                or (real_seq_acc == best_real_acc and real_char_acc > best_real_char_acc)
                or (real_seq_acc == best_real_acc and real_char_acc == best_real_char_acc and real_loss < best_real_loss)
            )
            if is_improved:
                best_real_acc = real_seq_acc
                best_real_char_acc = real_char_acc
                best_real_loss = real_loss
                real_ckpt_data = {
                    'epoch': epoch,
                    'arch': arch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'real_acc': real_seq_acc,
                    'real_char_acc': real_char_acc,
                    'real_loss': real_loss,
                    'vocab': converter.character,
                    'is_real_benchmark': True
                }
                torch.save(real_ckpt_data, best_model_path)
                torch.save(real_ckpt_data, best_real_model_path)
                print(f"\n   >>> [★ NEW BEST REAL CHECKPOINT SAVED ★] -> {best_model_path}")
                print(f"       Exact Sequence Match on REAL cards: {best_real_acc * 100:.2f}%")
                print(f"       Character Accuracy on REAL cards   : {best_real_char_acc * 100:.2f}%\n")
            else:
                print(f"\n   >>> [NO IMPROVEMENT] Keeping previous best weights (Seq: {max(best_real_acc, 0.0) * 100:.2f}%, Char: {max(best_real_char_acc, 0.0) * 100:.2f}%)\n")

            if effective_scheduler == "plateau":
                scheduler.step(real_char_acc)

            if mlflow_module:
                try:
                    mlflow_module.log_metrics({
                        "real_val_loss": real_loss,
                        "real_val_seq_acc": real_seq_acc,
                        "real_val_char_acc": real_char_acc
                    }, step=epoch)
                except Exception as e:
                    print(f"[!] Warning: Failed to log real validation metrics to MLflow: {e}")

        if effective_scheduler == "plateau" and real_val_loader is None and should_run_synth_val:
            scheduler.step(char_acc)

        print("-" * 70)

    print("\n" + "=" * 70)
    print("  Training Completed Successfully!")
    if real_val_dataset:
        print(f"  - Best REAL Card Sequence Accuracy    : {max(best_real_acc, 0.0) * 100:.2f}%")
        print(f"  - Best REAL Card Character Accuracy   : {max(best_real_char_acc, 0.0) * 100:.2f}%")
    print(f"  - Best Synthetic Sequence Accuracy   : {max(best_val_acc, 0.0) * 100:.2f}%")
    print(f"  - Best Synthetic Character Accuracy  : {max(best_char_acc, 0.0) * 100:.2f}%")
    print(f"  - Deployed Checkpoint Path           : {best_model_path}")
    print("=" * 70)

    # Post-training MLflow artifact logging and export
    if mlflow_module:
        try:
            print("\n[*] Uploading artifacts and model files to MLflow server...")
            final_metrics = {
                "best_val_seq_acc": best_val_acc,
                "best_val_char_acc": best_char_acc
            }
            if real_val_dataset:
                final_metrics["best_real_seq_acc"] = best_real_acc
                final_metrics["best_real_char_acc"] = best_real_char_acc
            mlflow_module.log_metrics(final_metrics)

            # 1. Log checkpoint
            if os.path.exists(best_model_path):
                mlflow_module.log_artifact(best_model_path, artifact_path="checkpoints")
            if os.path.exists(best_real_model_path):
                mlflow_module.log_artifact(best_real_model_path, artifact_path="checkpoints")

            # 2. Export and log mobile models
            try:
                from export_model import export_models
                export_models(best_model_path)
                mobile_pt = os.path.join(config.CHECKPOINTS_DIR, "model_mobile.pt")
                vocab_txt = os.path.join(config.CHECKPOINTS_DIR, "vocab.txt")
                onnx_file = os.path.join(config.CHECKPOINTS_DIR, "model.onnx")

                if os.path.exists(mobile_pt):
                    mlflow_module.log_artifact(mobile_pt, artifact_path="mobile_deployment")
                if os.path.exists(vocab_txt):
                    mlflow_module.log_artifact(vocab_txt, artifact_path="mobile_deployment")
                if os.path.exists(onnx_file):
                    mlflow_module.log_artifact(onnx_file, artifact_path="mobile_deployment")
            except Exception as e:
                print(f"[!] Note: Mobile export info: {e}")

            # 3. Log sample predictions report
            if last_sample_preds:
                samples_report = os.path.join(config.CHECKPOINTS_DIR, "sample_predictions.txt")
                with open(samples_report, "w", encoding="utf-8") as f:
                    f.write("Sample Predictions at End of Training\n")
                    f.write("=" * 60 + "\n")
                    for i, (gt, pr) in enumerate(zip(last_sample_gts[:50], last_sample_preds[:50])):
                        status = "EXACT MATCH" if gt == pr else "MISMATCH"
                        f.write(f"[{i+1:02d}] [{status}] GT: '{gt}' | Pred: '{pr}'\n")
                mlflow_module.log_artifact(samples_report, artifact_path="reports")

            mlflow_module.end_run()
            print("[+] MLflow run successfully finalized.")
        except Exception as e:
            print(f"[!] Warning: Error finalizing MLflow run: {e}")

    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train lightweight Persian OCR model with live progress & MLflow")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Learning rate")
    parser.add_argument("--mlflow_uri", type=str, default=config.MLFLOW_TRACKING_URI, help="MLflow Tracking Server URI (default: http://172.16.101.42:8082)")
    parser.add_argument("--experiment_name", type=str, default=config.MLFLOW_EXPERIMENT_NAME, help="MLflow experiment name")
    parser.add_argument("--run_name", type=str, default=None, help="MLflow run name (optional)")
    parser.add_argument("--no_mlflow", action="store_true", help="Disable MLflow logging")
    parser.add_argument("--val_interval", type=int, default=1, help="Interval in epochs for synthetic validation (default: 1)")
    parser.add_argument("--real_val_file", type=str, default=config.REAL_VAL_FILE, help="Path to real validation data file (default: data/real_val.txt)")
    parser.add_argument("--real_val_interval", type=int, default=config.REAL_VAL_INTERVAL, help="Interval in epochs for real data benchmark (default: 1)")
    parser.add_argument("--scheduler", type=str, default="auto", choices=["auto", "plateau", "cosine"], help="LR scheduler: 'auto' uses plateau on real val when available, else cosine")
    parser.add_argument("--arch", type=str, default="strong", choices=["strong", "mobile"], help="OCR architecture: 'strong' (ResNet-SE + BiLSTM-256) or 'mobile' (legacy DW-sep + BiLSTM-128)")
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_mlflow=not args.no_mlflow,
        mlflow_uri=args.mlflow_uri,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        val_interval=args.val_interval,
        real_val_file=args.real_val_file,
        real_val_interval=args.real_val_interval,
        scheduler_type=args.scheduler,
        arch=args.arch
    )
