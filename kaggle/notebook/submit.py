import base64
import json
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


class ResidualSR(nn.Module):
    def __init__(self, in_channels=1, features=64, num_blocks=12, scale=2):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(in_channels, features, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(features) for _ in range(num_blocks)])
        self.body_tail = nn.Conv2d(features, features, 3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(features, features * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.GELU(),
            nn.Conv2d(features, in_channels, 3, padding=1),
        )

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        feat = self.head(x)
        feat = feat + self.body_tail(self.body(feat))
        return base + self.upsample(feat)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        groups = 8 if out_channels >= 8 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.downsample = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x):
        feat = self.conv(x)
        return feat, self.downsample(feat)


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetSR(nn.Module):
    def __init__(self, in_channels=1, base_channels=32, scale=2):
        super().__init__()
        self.scale = scale
        self.stem = ConvBlock(in_channels, base_channels)
        self.down1 = DownBlock(base_channels, base_channels * 2)
        self.down2 = DownBlock(base_channels * 2, base_channels * 4)
        self.down3 = DownBlock(base_channels * 4, base_channels * 8)
        self.bottleneck = ConvBlock(base_channels * 8, base_channels * 8)
        self.up3 = UpBlock(base_channels * 8, base_channels * 8, base_channels * 4)
        self.up2 = UpBlock(base_channels * 4, base_channels * 4, base_channels * 2)
        self.up1 = UpBlock(base_channels * 2, base_channels * 2, base_channels)
        self.fuse = ConvBlock(base_channels, base_channels)
        self.to_hr = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_channels, in_channels, 3, padding=1),
        )

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        x0 = self.stem(x)
        s1, x1 = self.down1(x0)
        s2, x2 = self.down2(x1)
        s3, x3 = self.down3(x2)
        x4 = self.bottleneck(x3)
        x = self.up3(x4, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        x = self.fuse(x)
        return base + self.to_hr(x)


def build_model(name, kwargs):
    if name == "residual_sr":
        return ResidualSR(**kwargs)
    if name == "unet_sr":
        return UNetSR(**kwargs)
    raise KeyError(name)


def strip_module_prefix(state_dict):
    if all(key.startswith("module.") for key in state_dict):
        return {key[len("module.") :]: value for key, value in state_dict.items()}
    return state_dict


def find_checkpoint():
    candidates = [
        "/kaggle/input/kla-models/best.pt",
        "/kaggle/input/kla-model-weights/best.pt",
        "/kaggle/input/kla-models/last.pt",
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    for suffix in ("*.pt", "*.pth", "*.ckpt"):
        matches = list(Path("/kaggle/input").rglob(suffix))
        if matches:
            return str(matches[0])
    return None


def find_torchscript_model():
    candidates = [
        "/kaggle/input/kla-models/model.pt",
        "/kaggle/input/kla-model-weights/model.pt",
        "/kaggle/input/kla-torchscript/model.pt",
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    matches = list(Path("/kaggle/input").rglob("model.pt"))
    if matches:
        return str(matches[0])
    return None


def classical_restore(lr):
    kernel = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=lr.device) / 16.0
    kernel = kernel.view(1, 1, 3, 3)
    blurred = F.conv2d(lr, kernel, padding=1)
    return F.interpolate(blurred, scale_factor=2, mode="bilinear", align_corners=False).clamp(0.0, 1.0)


def load_restorer(device):
    torchscript_path = find_torchscript_model()
    if torchscript_path is not None:
        model = torch.jit.load(torchscript_path, map_location=device)
        model.eval()
        print(f"Loaded TorchScript model: {torchscript_path}")
        return model

    checkpoint_path = find_checkpoint()
    if checkpoint_path is None:
        print("No checkpoint found under /kaggle/input, using classical fallback.")
        return None

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = checkpoint.get("model_name", "residual_sr")
    model_kwargs = checkpoint.get("model_kwargs", {"in_channels": 1, "features": 64, "num_blocks": 12, "scale": 2})
    model = build_model(model_name, model_kwargs)
    model.load_state_dict(strip_module_prefix(checkpoint["state_dict"]))
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Model: {model_name}")
    return model


def predict_with_tta(model, lr):
    if model is None:
        return classical_restore(lr)

    transforms = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[-1]),
        lambda x: torch.flip(x, dims=[-2]),
        lambda x: torch.flip(x, dims=[-1, -2]),
    ]
    preds = []
    for transform in transforms:
        pred = model(transform(lr))
        preds.append(transform(pred))
    return torch.stack(preds, dim=0).mean(dim=0).clamp(0.0, 1.0)


def write_submission_csv(submission_dir):
    rows = []
    files = sorted([f for f in os.listdir(submission_dir) if f.endswith(".npy")])
    for idx, file in enumerate(files, start=1):
        arr = np.load(os.path.join(submission_dir, file))
        buffer = BytesIO()
        np.save(buffer, arr)
        rows.append({"id": idx, "npy_base64": base64.b64encode(buffer.getvalue()).decode()})
    pd.DataFrame(rows).to_csv("/kaggle/working/submission.csv", index=False)
    print("submission created with", len(rows), "rows")


def main():
    input_dir = Path("/kaggle/input/competition-data/test/NoisyLR")
    output_dir = Path("/kaggle/working/submission")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_restorer(device)

    file_paths = sorted(input_dir.glob("*.npy"))
    with torch.no_grad():
        for path in file_paths:
            lr = np.load(path).astype(np.float32)
            tensor = torch.from_numpy(lr[None, None]).to(device)
            pred = predict_with_tta(model, tensor)[0, 0].cpu().numpy().astype(np.float32)
            np.save(output_dir / path.name, pred)

    write_submission_csv(output_dir)


if __name__ == "__main__":
    main()
