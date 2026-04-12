from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from kla_restore.data import RestorationTrainDataset, create_split_file, load_split_file, prepare_model_inputs
from kla_restore.losses import CombinedLoss
from kla_restore.metrics import compute_batch_metrics
from kla_restore.models import build_model
from kla_restore.utils import extract_image_prediction, seed_everything


def _make_grad_scaler(device: torch.device, enabled: bool):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled and device.type == "cuda")
    return torch.cuda.amp.GradScaler(enabled=enabled and device.type == "cuda")


def _autocast(device: torch.device, enabled: bool):
    if hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    if device.type == "cuda":
        return torch.cuda.amp.autocast(enabled=enabled)
    return torch.autocast(device_type=device.type, enabled=False)


def _input_feature_flags(model_cfg: dict[str, Any]) -> dict[str, Any]:
    kwargs = model_cfg.get("kwargs", {})
    raw_in_channels = kwargs.get("in_channels", 1)
    inferred_use_degradation = int(raw_in_channels or 1) > 1
    use_degradation_map = bool(
        model_cfg.get(
            "use_degradation_map",
            kwargs.get("use_degradation_map", inferred_use_degradation),
        )
    )
    append_noise_map = bool(model_cfg.get("append_noise_map", kwargs.get("use_noise_map_input", False)))
    append_gat_input = bool(model_cfg.get("append_gat_input", kwargs.get("use_gat_input", False)))
    filter_bank = list(model_cfg.get("filter_bank", kwargs.get("filter_bank", [])) or [])
    return {
        "use_degradation_map": use_degradation_map,
        "append_noise_map": append_noise_map,
        "append_gat_input": append_gat_input,
        "filter_bank": filter_bank,
    }


def _bucket_metrics(preds: np.ndarray, targets: np.ndarray, buckets: list[str]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    unique_buckets = sorted(set(buckets))
    for bucket in unique_buckets:
        indices = [idx for idx, value in enumerate(buckets) if value == bucket]
        if not indices:
            continue
        bucket_preds = preds[indices]
        bucket_targets = targets[indices]
        bucket_metrics = compute_batch_metrics(bucket_preds, bucket_targets)
        metrics[f"{bucket}_count"] = float(len(indices))
        metrics[f"{bucket}_psnr"] = bucket_metrics["psnr"]
        metrics[f"{bucket}_ssim"] = bucket_metrics["ssim"]
    return metrics


def _build_loaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader, dict[str, object]]:
    data_cfg = config["data"]
    split_path = Path(data_cfg["split_file"])
    if not split_path.exists():
        create_split_file(
            gt_dir=data_cfg["gt_dir"],
            lr_dir=data_cfg["lr_dir"],
            output_path=split_path,
            val_fraction=float(data_cfg.get("val_fraction", 0.1)),
            seed=int(config.get("seed", 42)),
        )
    split = load_split_file(split_path)

    train_dataset = RestorationTrainDataset(
        gt_dir=data_cfg["gt_dir"],
        lr_dir=data_cfg["lr_dir"],
        sample_ids=list(split["train_ids"]),
        patch_size_hr=int(data_cfg.get("patch_size_hr", 256)),
        patch_sizes_hr=[int(item) for item in data_cfg.get("patch_sizes_hr", [])],
        scale=int(data_cfg.get("scale", 2)),
        augment=True,
        synthetic_prob=float(data_cfg.get("synthetic_prob", 0.0)),
        lr_aug_prob=float(data_cfg.get("lr_aug_prob", 0.0)),
        hard_patch_mining=bool(data_cfg.get("hard_patch_mining", False)),
        hard_patch_candidates=int(data_cfg.get("hard_patch_candidates", 8)),
        hard_patch_score_power=float(data_cfg.get("hard_patch_score_power", 1.5)),
    )
    val_dataset = RestorationTrainDataset(
        gt_dir=data_cfg["gt_dir"],
        lr_dir=data_cfg["lr_dir"],
        sample_ids=list(split["val_ids"]),
        patch_size_hr=0,
        scale=int(data_cfg.get("scale", 2)),
        augment=False,
        synthetic_prob=0.0,
        lr_aug_prob=0.0,
        return_bucket=True,
    )

    loader_kwargs = {
        "num_workers": int(data_cfg.get("num_workers", 4)),
        "pin_memory": True,
        "persistent_workers": int(data_cfg.get("num_workers", 4)) > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(data_cfg.get("batch_size", 16)),
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(data_cfg.get("val_batch_size", data_cfg.get("batch_size", 16))),
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, split


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    model_name: str,
    model_kwargs: dict[str, Any],
    config: dict[str, Any],
    epoch: int,
    metrics: dict[str, float],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: Any | None = None,
    best_psnr: float | None = None,
) -> None:
    if isinstance(model, torch.nn.DataParallel):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()

    payload = {
        "epoch": epoch,
        "model_name": model_name,
        "model_kwargs": model_kwargs,
        "state_dict": state_dict,
        "config": config,
        "metrics": metrics,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    if best_psnr is not None:
        payload["best_psnr"] = best_psnr
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _append_history(path: Path, row: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def train_from_config(config: dict[str, Any]) -> None:
    seed_everything(int(config.get("seed", 42)))

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, split = _build_loaders(config)
    model_cfg = config["model"]
    model_name = model_cfg["name"]
    model_kwargs = model_cfg.get("kwargs", {})
    input_feature_flags = _input_feature_flags(model_cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, **model_kwargs)
    if device.type == "cuda" and torch.cuda.device_count() > 1 and bool(config["training"].get("data_parallel", True)):
        model = torch.nn.DataParallel(model)
    model.to(device)

    loss_fn = CombinedLoss(
        charbonnier_weight=float(config["loss"].get("charbonnier", 1.0)),
        l1_weight=float(config["loss"].get("l1", 0.0)),
        ssim_weight=float(config["loss"].get("ssim", 0.0)),
        ms_ssim_weight=float(config["loss"].get("ms_ssim", 0.0)),
        gradient_weight=float(config["loss"].get("gradient", 0.0)),
        laplacian_weight=float(config["loss"].get("laplacian", 0.0)),
        frequency_weight=float(config["loss"].get("frequency", 0.0)),
        edge_aux_weight=float(config["loss"].get("edge_aux", 0.0)),
    )
    loss_fn.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"].get("lr", 3e-4)),
        weight_decay=float(config["training"].get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config["training"].get("epochs", 40)),
        eta_min=float(config["training"].get("min_lr", 1e-6)),
    )
    amp_enabled = device.type == "cuda" and bool(config["training"].get("amp", True))
    scaler = _make_grad_scaler(device, enabled=amp_enabled)

    history_path = output_dir / "history.csv"
    best_psnr = float("-inf")
    start_epoch = 1

    training_cfg = config["training"]
    resume_checkpoint = training_cfg.get("resume_checkpoint")
    init_checkpoint = training_cfg.get("init_checkpoint")
    if resume_checkpoint and init_checkpoint:
        raise ValueError("Specify only one of training.resume_checkpoint or training.init_checkpoint.")

    if resume_checkpoint:
        payload = torch.load(resume_checkpoint, map_location=device)
        state_dict = payload.get("state_dict", {})
        if isinstance(model, torch.nn.DataParallel):
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)
        if "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        if "scheduler_state" in payload:
            scheduler.load_state_dict(payload["scheduler_state"])
        if "scaler_state" in payload:
            scaler.load_state_dict(payload["scaler_state"])
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_psnr = float(payload.get("best_psnr", payload.get("metrics", {}).get("val_psnr", best_psnr)))
        print(f"resumed training from {resume_checkpoint} at epoch {start_epoch}")
    elif init_checkpoint:
        payload = torch.load(init_checkpoint, map_location=device)
        state_dict = payload.get("state_dict", payload.get("model_state"))
        if not state_dict:
            raise ValueError(f"Checkpoint {init_checkpoint} does not contain state_dict/model_state.")
        if isinstance(model, torch.nn.DataParallel):
            model.module.load_state_dict(state_dict, strict=True)
        else:
            model.load_state_dict(state_dict, strict=True)
        print(f"loaded initial weights from {init_checkpoint}")

    for epoch in range(start_epoch, int(config["training"].get("epochs", 40)) + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"epoch {epoch:03d} train", leave=False)

        for batch in progress:
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            model_input = prepare_model_inputs(lr, **input_feature_flags)

            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, enabled=amp_enabled):
                pred_output = model(model_input)
                loss, stats = loss_fn(pred_output, gt)

            scaler.scale(loss).backward()
            grad_clip = float(config["training"].get("grad_clip", 0.0))
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.detach())
            progress.set_postfix(loss=f"{stats['loss']:.4f}")

        scheduler.step()

        model.eval()
        val_loss = 0.0
        preds_all = []
        targets_all = []
        buckets_all: list[str] = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"epoch {epoch:03d} val", leave=False):
                lr = batch["lr"].to(device, non_blocking=True)
                gt = batch["gt"].to(device, non_blocking=True)
                model_input = prepare_model_inputs(lr, **input_feature_flags)

                with _autocast(device, enabled=amp_enabled):
                    pred_output = model(model_input)
                    loss, _ = loss_fn(pred_output, gt)

                val_loss += float(loss.detach())
                pred = extract_image_prediction(pred_output)
                preds_all.append(pred.clamp(0.0, 1.0).detach().cpu().numpy()[:, 0])
                targets_all.append(gt.detach().cpu().numpy()[:, 0])
                buckets_all.extend([str(item) for item in batch.get("bucket", [])])

        preds_np = np.concatenate(preds_all, axis=0)
        targets_np = np.concatenate(targets_all, axis=0)
        metrics = compute_batch_metrics(preds_np, targets_np)
        metrics.update(_bucket_metrics(preds_np, targets_np, buckets_all))

        epoch_stats = {
            "epoch": float(epoch),
            "train_loss": running_loss / max(len(train_loader), 1),
            "val_loss": val_loss / max(len(val_loader), 1),
            "val_psnr": metrics["psnr"],
            "val_ssim": metrics["ssim"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        epoch_stats.update(metrics)
        _append_history(history_path, epoch_stats)

        _save_checkpoint(
            output_dir / "last.pt",
            model=model,
            model_name=model_name,
            model_kwargs=model_kwargs,
            config=config,
            epoch=epoch,
            metrics=epoch_stats,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_psnr=best_psnr,
        )
        if epoch_stats["val_psnr"] > best_psnr:
            best_psnr = epoch_stats["val_psnr"]
            _save_checkpoint(
                output_dir / "best.pt",
                model=model,
                model_name=model_name,
                model_kwargs=model_kwargs,
                config=config,
                epoch=epoch,
                metrics=epoch_stats,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                best_psnr=best_psnr,
            )

        print(
            f"epoch={epoch} train_loss={epoch_stats['train_loss']:.4f} "
            f"val_loss={epoch_stats['val_loss']:.4f} "
            f"val_psnr={epoch_stats['val_psnr']:.3f} "
            f"val_ssim={epoch_stats['val_ssim']:.4f}"
        )
        bucket_pairs = []
        for bucket in ("dark_easy", "stochastic_granular", "fine_line_texture", "mixed_normal"):
            key = f"{bucket}_psnr"
            if key in epoch_stats:
                bucket_pairs.append(f"{bucket}={epoch_stats[key]:.3f}")
        if bucket_pairs:
            print("bucket_psnr " + " ".join(bucket_pairs))

    summary = {
        "best_val_psnr": best_psnr,
        "train_count": len(split["train_ids"]),
        "val_count": len(split["val_ids"]),
        **input_feature_flags,
    }
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
