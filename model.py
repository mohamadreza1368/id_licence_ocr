import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """
    Lightweight Depthwise Separable Convolution (MobileNet style)
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(
            in_channels, in_channels, kernel_size=3,
            stride=stride, padding=1, groups=in_channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.Hardswish()

    def forward(self, x):
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class SqueezeExcite(nn.Module):
    """
    Channel attention (SE block): helps suppress background security patterns
    and green field labels while amplifying printed ink strokes.
    """
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class ResSEBlock(nn.Module):
    """
    Residual Convolutional Block with Squeeze-and-Excitation attention.
    Much stronger gradient flow and feature capacity than plain DW-sep stacks.
    """
    def __init__(self, in_channels, out_channels, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.se = SqueezeExcite(out_channels) if use_se else nn.Identity()

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + self.shortcut(x))
        return out


class MobileOCRNet(nn.Module):
    """
    Legacy ultra-lightweight Mobile OCR Architecture (~4MB):
    - MobileNet-style Depthwise Separable Convolutions
    - BiLSTM (hidden=128)
    - Linear projection + CTC Loss
    """
    def __init__(self, num_classes, in_channels=3, rnn_hidden=128):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.Hardswish(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            DepthwiseSeparableConv(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            DepthwiseSeparableConv(64, 128),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            DepthwiseSeparableConv(128, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            DepthwiseSeparableConv(256, 256),
            nn.Conv2d(256, 256, kernel_size=(2, 1), bias=False),
            nn.BatchNorm2d(256),
            nn.Hardswish()
        )

        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=rnn_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.1
        )

        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        features = self.features(x)
        features = features.squeeze(2).permute(0, 2, 1)
        rnn_out, _ = self.rnn(features)
        logits = self.fc(rnn_out)
        return logits.permute(1, 0, 2).log_softmax(2)

    def predict(self, x):
        log_probs = self.forward(x)
        return log_probs.permute(1, 0, 2).argmax(dim=2)


class StrongOCRNet(nn.Module):
    """
    Stronger ResNet-SE + BiLSTM OCR Architecture (still fast & deployable):
    - Full 3x3 Residual blocks with Squeeze-and-Excitation channel attention
    - Keeps width downsampling at 4x (compatible with w // 4 CTC input_lengths)
    - Deeper sequence modeling: 2-layer BiLSTM (hidden=256 -> 512 dim) + LayerNorm + Dropout
    Ideal for full-row Persian ID card crops (green label + textured bg + wear/blur).
    """
    def __init__(self, num_classes, in_channels=3, rnn_hidden=256, dropout=0.2):
        super().__init__()

        # Height: 32 -> 16 -> 8 -> 4 -> 2 -> 1 | Width: W -> W/2 -> W/4 (kept at W/4)
        self.features = nn.Sequential(
            # Stem: (32, W) -> (16, W/2)
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            ResSEBlock(48, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Stage 2: (16, W/2) -> (8, W/4)
            ResSEBlock(64, 128),
            ResSEBlock(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Stage 3: (8, W/4) -> (4, W/4)
            ResSEBlock(128, 256),
            ResSEBlock(256, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Stage 4: (4, W/4) -> (2, W/4)
            ResSEBlock(256, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Stage 5: (2, W/4) -> (1, W/4)
            nn.Conv2d(256, 256, kernel_size=(2, 1), bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
        )

        self.cnn_norm = nn.LayerNorm(256)
        self.cnn_drop = nn.Dropout(dropout * 0.5)

        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=rnn_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(rnn_hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden * 2, num_classes),
        )

    def forward(self, x):
        """
        Input: [B, C, H=32, W]
        Returns: log_probs [T, B, num_classes] for CTC Loss
        """
        features = self.features(x)              # [B, 256, 1, W/4]
        features = features.squeeze(2).permute(0, 2, 1)  # [B, W/4, 256]
        features = self.cnn_drop(self.cnn_norm(features))

        rnn_out, _ = self.rnn(features)          # [B, W/4, 2*rnn_hidden]
        logits = self.head(rnn_out)              # [B, W/4, num_classes]
        return logits.permute(1, 0, 2).log_softmax(2)

    def predict(self, x):
        log_probs = self.forward(x)
        return log_probs.permute(1, 0, 2).argmax(dim=2)


def build_ocr_model(num_classes: int, arch: str = "strong") -> nn.Module:
    arch = (arch or "strong").lower()
    if arch in ("strong", "resnet_se", "v2"):
        return StrongOCRNet(num_classes=num_classes)
    elif arch in ("mobile", "v1", "legacy"):
        return MobileOCRNet(num_classes=num_classes)
    raise ValueError(f"Unknown OCR architecture '{arch}'. Choose 'strong' or 'mobile'.")
