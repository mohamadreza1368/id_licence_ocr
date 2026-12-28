import os
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import config
from tokenizer import CTCLabelConverter

class PersianOCRDataset(Dataset):
    def __init__(self, label_file, is_train=True, augment=None):
        super().__init__()
        self.is_train = is_train
        self.augment = augment if augment is not None else is_train
        self.samples = []

        if os.path.exists(label_file):
            with open(label_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        img_path = parts[0].strip()
                        label = parts[1].strip()
                        self.samples.append((img_path, label))

        print(f"[*] Loaded {len(self.samples)} samples from: {os.path.basename(label_file)} (Augmentations: {'ON' if self.augment else 'OFF'})")

        if self.augment:
            # Domain-specific text crop augmentations for Persian ID text
            self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25)
            self.blur = T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.2))
            self.grayscale = T.RandomGrayscale(p=1.0)
            self.affine = T.RandomAffine(degrees=(-3, 3), translate=(0.02, 0.04), scale=(0.96, 1.04), shear=(-2, 2), fill=255)
            self.perspective = T.RandomPerspective(distortion_scale=0.08, p=1.0, fill=255)
            self.erasing = T.RandomErasing(p=1.0, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0.0)

    def __len__(self):
        return len(self.samples)

    def apply_augmentations(self, img: Image.Image) -> Image.Image:
        # 1. Color / Brightness / Contrast jitter (simulates indoor lighting, shadow, flash)
        if random.random() < 0.65:
            img = self.color_jitter(img)

        # 2. Camera focus blur / motion blur (simulates slight phone camera shake)
        if random.random() < 0.35:
            img = self.blur(img)

        # 3. Grayscale conversion (some cameras/scans lose saturation)
        if random.random() < 0.15:
            img = self.grayscale(img)

        # 4. Subtle rotation / skew / perspective (crop angle imperfection)
        if random.random() < 0.45:
            img = self.affine(img)
        if random.random() < 0.30:
            img = self.perspective(img)

        return img

    def preprocess_image(self, img: Image.Image):
        if self.augment:
            img = self.apply_augmentations(img)

        # Target height is 32
        w, h = img.size
        scale = config.IMG_HEIGHT / float(h)
        new_w = max(config.MIN_WIDTH, min(config.MAX_WIDTH, int(w * scale)))

        # Ensure new_w is divisible by 4 (since downsampling along width is 4x)
        if new_w % 4 != 0:
            new_w = (new_w // 4 + 1) * 4

        resized_img = img.resize((new_w, config.IMG_HEIGHT), Image.Resampling.BILINEAR)

        # Convert to tensor [3, H, W] in range [-1, 1]
        tensor = TF.to_tensor(resized_img)
        tensor = TF.normalize(tensor, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

        # 5. Tensor-level sensor noise & scratch/glare cutout
        if self.augment:
            if random.random() < 0.30:
                # Sensor ISO noise in low-light camera shots
                noise = torch.randn_like(tensor) * 0.04
                tensor = torch.clamp(tensor + noise, -1.0, 1.0)
            if random.random() < 0.25:
                # Small scratch or reflection spot
                tensor = self.erasing(tensor)

        return tensor

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                img_tensor = self.preprocess_image(img)
            return img_tensor, label
        except Exception:
            blank = Image.new("RGB", (config.MIN_WIDTH, config.IMG_HEIGHT), color=(255, 255, 255))
            return self.preprocess_image(blank), label


def ocr_collate_fn(batch, converter: CTCLabelConverter):
    """
    Collate function to batch variable-width images and prepare CTC targets.
    """
    images, labels = zip(*batch)

    # Find max width in this batch
    max_w = max(img.shape[2] for img in images)

    # Pad images on the right with 0 (which is 0.5 normalized)
    padded_images = []
    input_lengths = []
    for img in images:
        c, h, w = img.shape
        pad_w = max_w - w
        if pad_w > 0:
            padded = torch.nn.functional.pad(img, (0, pad_w, 0, 0), value=0.0)
        else:
            padded = img
        padded_images.append(padded)
        # Sequence length after 4x downsampling in the CNN (use actual unpadded width)
        input_lengths.append(w // 4)

    padded_images = torch.stack(padded_images, dim=0)

    # Encode labels for CTC
    encoded_targets, target_lengths = converter.encode(labels)

    targets_tensor = torch.tensor(encoded_targets, dtype=torch.long)
    input_lengths_tensor = torch.tensor(input_lengths, dtype=torch.long)
    target_lengths_tensor = torch.tensor(target_lengths, dtype=torch.long)

    return padded_images, targets_tensor, input_lengths_tensor, target_lengths_tensor, labels
