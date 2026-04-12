#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from data import build_datasets, collate_restoration_batch
from features import FeatureConfig, feature_channel_names
from models import build_model
from losses import RestorationLoss
from metrics import compute_batch_metrics
from utils import CSVLogger, ModelEMA, load_config, save_image, save_json, set_deterministic


def infer_feature_dims(feature_config: FeatureConfig) -> tuple[int, int]:
    raw_channels = 3 if feature_config.keep_rgb else 1
    input_channels = raw_channels + max(len(feature_channel_names(feature_config)) - 1, 0)
    output_channels = 3 if feature_config.keep_rgb else 1
    return input_channels, output_channels


def build_model_from_config(config: dict[str, Any]) -> torch.nn.Module:
    feature_config = FeatureConfig.from_dict(config["features"])
    in_channels, out_channels = infer_feature_dims(feature_config)
    model_cfg = config["model"]
    kwargs = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "scale_factor": int(config["task"].get("scale_factor", 1)),
        **{key: value for key, value in model_cfg.items() if key != "name"},
    }
    return build_model(model_cfg["name"], **kwargs)


def make_loaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    feature_config = FeatureConfig.from_dict(config["features"])
    train_dataset, val_dataset = build_datasets(config, feature_config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["train"].get("num_workers", 4)),
        pin_memory=True,
        persistent_workers=int(config["train"].get("num_workers", 4)) > 0,
        collate_fn=collate_restoration_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["val"].get("batch_size", config["train"]["batch_size"])),
        shuffle=False,
        num_workers=int(config["val"].get("num_workers", config["train"].get("num_workers", 4))),
        pin_memory=True,
        persistent_workers=int(config["val"].get("num_workers", config["train"].get("num_workers", 4))) > 0,
        collate_fn=collate_restoration_batch,
    )
    return train_loader, val_loader


def save_validation_visuals(
    batch: dict[str, Any],
    preds: torch.Tensor,
    output_dir: Path,
    max_items: int = 4,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(min(max_items, preds.shape[0])):
        sample_id = batch["id"][idx]
        gt_h, gt_w = batch["gt_shapes"][idx]
        input_h, input_w = batch["lr_shapes"][idx]
        pred = preds[idx, :, :gt_h, :gt_w].detach().cpu().numpy().transpose(1, 2, 0)
        gt = batch["target"][idx, :, :gt_h, :gt_w].detach().cpu().numpy().transpose(1, 2, 0)
        lr = batch["x_raw"][idx, :, :input_h, :input_w].detach().cpu().numpy().transpose(1, 2, 0)
        if pred.shape[:2] != lr.shape[:2]:
            lr = np.repeat(np.repeat(lr, pred.shape[0] // lr.shape[0], axis=0), pred.shape[1] // lr.shape[1], axis=1)
        panel = np.concatenate([lr, pred, gt], axis=1)
        save_image(output_dir / f"{sample_id}.png", panel)


def _make_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]):
    sched_cfg = config["train"].get("scheduler", {"name": "cosine"})
    name = str(sched_cfg.get("name", "cosine")).lower()
    if name == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=list(sched_cfg.get("milestones", [60, 90])),
            gamma=float(sched_cfg.get("gamma", 0.5)),
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config["train"]["epochs"]),
        eta_min=float(sched_cfg.get("min_lr", 1e-6)),
    )


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    ema: ModelEMA | None,
    epoch: int,
    best_psnr: float,
    best_ssim: float,
    config: dict[str, Any],
) -> None:
    model_state = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
    payload = {
        "epoch": epoch,
        "model_state": model_state,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "ema_state": None if ema is None else ema.state_dict(),
        "best_psnr": best_psnr,
        "best_ssim": best_ssim,
        "config": config,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def validate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: RestorationLoss,
    amp_enabled: bool,
    output_dir: Path | None = None,
) -> dict[str, float]:
    model.eval()
    losses = []
    preds_all = []
    targets_all = []
    visuals_written = False
    autocast = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast
    with torch.no_grad():
        for batch in tqdm(loader, desc="validate", leave=False):
            features = batch["features"].to(device, non_blocking=True)
            x_raw = batch["x_raw"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            with autocast(device_type=device.type, enabled=amp_enabled):
                pred = model(features, x_raw)
                loss, _ = loss_fn(pred, target)
            losses.append(float(loss.detach()))
            pred = pred.clamp(0.0, 1.0)

            for idx in range(pred.shape[0]):
                gt_h, gt_w = batch["gt_shapes"][idx]
                preds_all.append(pred[idx, :, :gt_h, :gt_w].detach().cpu().numpy())
                targets_all.append(target[idx, :, :gt_h, :gt_w].detach().cpu().numpy())

            if output_dir is not None and not visuals_written:
                save_validation_visuals(batch, pred, output_dir)
                visuals_written = True

    pred_np = np.stack(preds_all, axis=0)
    target_np = np.stack(targets_all, axis=0)
    metrics = compute_batch_metrics(pred_np, target_np)
    metrics["val_loss"] = float(np.mean(losses))
    return metrics


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loss_fn: RestorationLoss,
    device: torch.device,
    grad_clip: float,
    amp_enabled: bool,
    ema: ModelEMA | None,
) -> dict[str, float]:
    model.train()
    autocast = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast
    total_loss = 0.0
    steps = 0
    for batch in tqdm(loader, desc="train", leave=False):
        features = batch["features"].to(device, non_blocking=True)
        x_raw = batch["x_raw"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            pred = model(features, x_raw)
            loss, _ = loss_fn(pred, target)
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model.module if isinstance(model, torch.nn.DataParallel) else model)
        total_loss += float(loss.detach())
        steps += 1
    return {"train_loss": total_loss / max(steps, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a supervised grayscale restoration model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(config["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "resolved_config.json", config)

    set_deterministic(int(config["train"].get("seed", 42)), deterministic=bool(config["train"].get("deterministic", True)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(config)
    model = build_model_from_config(config).to(device)
    if torch.cuda.device_count() > 1 and bool(config["train"].get("data_parallel", False)):
        model = torch.nn.DataParallel(model)

    loss_fn = RestorationLoss(
        l1_weight=float(config["loss"].get("l1_weight", 1.0)),
        ssim_weight=float(config["loss"].get("ssim_weight", 0.2)),
        gradient_weight=float(config["loss"].get("gradient_weight", 0.1)),
        fft_weight=float(config["loss"].get("fft_weight", 0.1)),
        gradient_mode=str(config["loss"].get("gradient_mode", "scharr")),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"].get("lr", 2e-4)),
        weight_decay=float(config["train"].get("weight_decay", 1e-4)),
    )
    scheduler = _make_scheduler(optimizer, config)
    amp_enabled = bool(config["train"].get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=amp_enabled)
    ema = ModelEMA(model.module if isinstance(model, torch.nn.DataParallel) else model, decay=float(config["train"].get("ema_decay", 0.999))) if bool(config["train"].get("ema", True)) else None

    start_epoch = 1
    best_psnr = float("-inf")
    best_ssim = float("-inf")
    if args.resume:
        payload = torch.load(args.resume, map_location=device)
        state = payload["model_state"]
        if isinstance(model, torch.nn.DataParallel):
            model.module.load_state_dict(state)
        else:
            model.load_state_dict(state)
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        scaler.load_state_dict(payload["scaler_state"])
        if ema is not None and payload.get("ema_state") is not None:
            ema.load_state_dict(payload["ema_state"])
        start_epoch = int(payload["epoch"]) + 1
        best_psnr = float(payload.get("best_psnr", best_psnr))
        best_ssim = float(payload.get("best_ssim", best_ssim))

    writer = SummaryWriter(log_dir=str(output_dir / "tb"))
    logger = CSVLogger(
        output_dir / "history.csv",
        ["epoch", "lr", "train_loss", "val_loss", "psnr", "ssim", "mae", "fft_error"],
    )

    for epoch in range(start_epoch, int(config["train"]["epochs"]) + 1):
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            loss_fn=loss_fn,
            device=device,
            grad_clip=float(config["train"].get("grad_clip", 0.0)),
            amp_enabled=amp_enabled,
            ema=ema,
        )
        scheduler.step()

        eval_model = ema.ema if ema is not None and bool(config["val"].get("use_ema", True)) else (model.module if isinstance(model, torch.nn.DataParallel) else model)
        metrics = validate_model(
            model=eval_model,
            loader=val_loader,
            device=device,
            loss_fn=loss_fn,
            amp_enabled=amp_enabled,
            output_dir=output_dir / "val_images" / f"epoch_{epoch:03d}",
        )

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_stats["train_loss"],
            **metrics,
        }
        logger.log(row)
        for key, value in row.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(key, float(value), epoch)

        save_checkpoint(output_dir / "last.pth", model, optimizer, scheduler, scaler, ema, epoch, best_psnr, best_ssim, config)
        if metrics["psnr"] > best_psnr:
            best_psnr = metrics["psnr"]
            save_checkpoint(output_dir / "best_psnr.pth", model, optimizer, scheduler, scaler, ema, epoch, best_psnr, best_ssim, config)
        if metrics["ssim"] > best_ssim:
            best_ssim = metrics["ssim"]
            save_checkpoint(output_dir / "best_ssim.pth", model, optimizer, scheduler, scaler, ema, epoch, best_psnr, best_ssim, config)

        print(
            f"epoch {epoch:03d} train_loss={train_stats['train_loss']:.4f} "
            f"val_loss={metrics['val_loss']:.4f} psnr={metrics['psnr']:.4f} ssim={metrics['ssim']:.4f}"
        )

    writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
