#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import build_datasets, collate_restoration_batch
from features import FeatureConfig
from losses import RestorationLoss
from train import build_model_from_config, validate_model
from utils import load_config, save_json, set_deterministic


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a trained restoration checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    set_deterministic(int(config["train"].get("seed", 42)), deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_config = FeatureConfig.from_dict(config["features"])
    _, val_dataset = build_datasets(config, feature_config)
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["val"].get("batch_size", config["train"].get("batch_size", 1))),
        shuffle=False,
        num_workers=int(config["val"].get("num_workers", config["train"].get("num_workers", 4))),
        pin_memory=True,
        collate_fn=collate_restoration_batch,
    )

    model = build_model_from_config(config).to(device)
    payload = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(payload["ema_state"]["ema"] if config["val"].get("use_ema", True) and payload.get("ema_state") else payload["model_state"])
    loss_fn = RestorationLoss(
        l1_weight=float(config["loss"].get("l1_weight", 1.0)),
        ssim_weight=float(config["loss"].get("ssim_weight", 0.2)),
        gradient_weight=float(config["loss"].get("gradient_weight", 0.1)),
        fft_weight=float(config["loss"].get("fft_weight", 0.1)),
        gradient_mode=str(config["loss"].get("gradient_mode", "scharr")),
    ).to(device)

    metrics = validate_model(
        model=model,
        loader=val_loader,
        device=device,
        loss_fn=loss_fn,
        amp_enabled=bool(config["train"].get("amp", True)) and device.type == "cuda",
        output_dir=Path(config["train"]["output_dir"]) / "validate_visuals",
    )
    save_json(Path(config["train"]["output_dir"]) / "validate_metrics.json", metrics)
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
