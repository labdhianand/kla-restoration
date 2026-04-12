#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from features import FeatureConfig, FeatureExtractor, feature_channel_names
from train import build_model_from_config
from utils import load_config, save_image, set_deterministic
from utils.io import load_image
from utils.padding import crop_to_shape


def _x8_ops():
    return [
        (lambda x: x, lambda x: x),
        (lambda x: torch.flip(x, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
        (lambda x: torch.flip(x, dims=[-2]), lambda x: torch.flip(x, dims=[-2])),
        (lambda x: torch.flip(x, dims=[-2, -1]), lambda x: torch.flip(x, dims=[-2, -1])),
        (lambda x: torch.rot90(x, k=1, dims=(-2, -1)), lambda x: torch.rot90(x, k=-1, dims=(-2, -1))),
        (lambda x: torch.flip(torch.rot90(x, k=1, dims=(-2, -1)), dims=[-1]), lambda x: torch.rot90(torch.flip(x, dims=[-1]), k=-1, dims=(-2, -1))),
        (lambda x: torch.flip(torch.rot90(x, k=1, dims=(-2, -1)), dims=[-2]), lambda x: torch.rot90(torch.flip(x, dims=[-2]), k=-1, dims=(-2, -1))),
        (lambda x: torch.rot90(x, k=3, dims=(-2, -1)), lambda x: torch.rot90(x, k=1, dims=(-2, -1))),
    ]


def _forward_ensemble(model: torch.nn.Module, features: torch.Tensor, x_raw: torch.Tensor, use_x8: bool) -> torch.Tensor:
    if not use_x8:
        return model(features, x_raw)
    preds = []
    for forward, invert in _x8_ops():
        feat_aug = forward(features)
        raw_aug = forward(x_raw)
        pred = model(feat_aug, raw_aug)
        preds.append(invert(pred))
    return torch.stack(preds, dim=0).mean(dim=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run restoration inference on one image or a folder.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--x8", action="store_true")
    parser.add_argument("--save-features", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_deterministic(int(config["train"].get("seed", 42)), deterministic=True)
    feature_config = FeatureConfig.from_dict(config["features"])
    extractor = FeatureExtractor(feature_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model_from_config(config).to(device).eval()
    payload = torch.load(args.checkpoint, map_location=device)
    state = payload["ema_state"]["ema"] if payload.get("ema_state") is not None else payload["model_state"]
    model.load_state_dict(state)

    input_path = Path(args.input)
    input_paths = [input_path] if input_path.is_file() else sorted(
        [path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}]
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_dir = output_dir / "features"
    if args.save_features:
        feature_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for path in input_paths:
            image = load_image(path)
            features_np, maps = extractor.compute_features(image)
            x_raw_np, _ = extractor.prepare_image(image)
            features = torch.from_numpy(features_np).unsqueeze(0).to(device)
            x_raw = torch.from_numpy(np.transpose(x_raw_np, (2, 0, 1))).unsqueeze(0).to(device)
            pred = _forward_ensemble(model, features, x_raw, use_x8=args.x8).clamp(0.0, 1.0)
            if pred.shape[-2:] != image.shape[:2]:
                pred = crop_to_shape(pred, image.shape[:2])
            pred_np = pred[0].cpu().numpy().transpose(1, 2, 0)
            save_image(output_dir / f"{path.stem}.png", pred_np)
            if args.save_features:
                for name, fmap in maps.items():
                    fmap_img = fmap
                    if fmap_img.ndim == 2:
                        fmap_img = (fmap_img - fmap_img.min()) / max(float(fmap_img.max() - fmap_img.min()), 1e-6)
                    save_image(feature_dir / f"{path.stem}_{name}.png", fmap_img)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
