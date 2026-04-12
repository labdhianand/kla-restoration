#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import build_datasets, collate_restoration_batch
from features import FeatureConfig
from kla_restore.data import RestorationTrainDataset, load_split_file, prepare_model_inputs
from kla_restore.inference import predict_with_tta
from kla_restore.metrics import compute_psnr, compute_ssim
from kla_restore.utils import extract_image_prediction, load_model_from_checkpoint
from metrics import compute_batch_metrics as compute_local_batch_metrics
from train import build_model_from_config
from utils import load_config as load_local_config


def _best_history_row(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    score_key = "val_psnr" if "val_psnr" in rows[0] else "psnr"
    return max(rows, key=lambda row: float(row[score_key]))


def _discover_models() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    internal_models = [
        ("residual_sr_baseline", ROOT / "outputs/checkpoints/residual_sr_baseline/best.pt"),
        ("dual_expert_sr_main", ROOT / "outputs/checkpoints/dual_expert_sr_main/best.pt"),
        ("dual_expert_sr_vst_pg", ROOT / "outputs/checkpoints/dual_expert_sr_vst_pg/best.pt"),
    ]
    for model_id, checkpoint in internal_models:
        if checkpoint.exists():
            entries.append({"model_id": model_id, "source_type": "internal_pt", "checkpoint": str(checkpoint)})

    arch_roots = [
        ROOT / "outputs/checkpoints/arch_zoo_e64d8",
        ROOT / "outputs/checkpoints/arch_zoo_remote_e64d8",
        ROOT / "outputs/checkpoints/arch_zoo_remote_extra_e64d8",
    ]
    best_per_run: dict[str, dict[str, Any]] = {}
    for root in arch_roots:
        if not root.exists():
            continue
        for history_path in root.glob("*/history.csv"):
            best = _best_history_row(history_path)
            if best is None:
                continue
            run_name = history_path.parent.name
            current = best_per_run.get(run_name)
            candidate = {
                "model_id": run_name,
                "source_type": "internal_pt",
                "checkpoint": str(history_path.parent / "best.pt"),
                "reported_psnr": float(best["val_psnr"]),
                "reported_ssim": float(best["val_ssim"]),
            }
            if current is None or candidate["reported_psnr"] > current["reported_psnr"]:
                best_per_run[run_name] = candidate
    entries.extend(best_per_run[key] for key in sorted(best_per_run))

    local_nafnet_checkpoint = ROOT / "outputs/nafnet_local_a4/best_psnr.pth"
    local_nafnet_config = ROOT / "outputs/nafnet_local_a4/resolved_config.json"
    if local_nafnet_checkpoint.exists() and local_nafnet_config.exists():
        entries.append(
            {
                "model_id": "nafnet_local_a4",
                "source_type": "local_nafnet",
                "checkpoint": str(local_nafnet_checkpoint),
                "config": str(local_nafnet_config),
            }
        )

    upstream_runs = [
        (
            "nafnet_upstream_proxy",
            ROOT / "third_party/NAFNet/experiments/kla_nafnet_x1_bicubic_fold0_fast/visualization",
            "3000",
        ),
        (
            "nafssr_t_upstream_x2",
            ROOT / "third_party/NAFNet/experiments/kla_nafssr_t_x2_fold0_fast/visualization",
            "5000",
        ),
    ]
    for model_id, vis_dir, step in upstream_runs:
        if vis_dir.exists():
            entries.append(
                {
                    "model_id": model_id,
                    "source_type": "upstream_visualization",
                    "visualization_dir": str(vis_dir),
                    "checkpoint_tag": step,
                }
            )

    entries.sort(key=lambda item: item["model_id"])
    return entries


def _to_display_image(array: np.ndarray) -> np.ndarray:
    image = np.asarray(array, dtype=np.float32)
    if image.ndim == 3 and image.shape[0] in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    return image


def _load_lr_upsampled(sample_id: str, lr_dir: Path, gt_shape: tuple[int, int]) -> np.ndarray:
    lr = np.load(lr_dir / f"{sample_id}.npy").astype(np.float32)
    if lr.ndim == 2:
        lr_t = torch.from_numpy(lr).unsqueeze(0).unsqueeze(0)
    else:
        lr_t = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0)
    if tuple(lr_t.shape[-2:]) != tuple(gt_shape):
        lr_t = F.interpolate(lr_t, size=gt_shape, mode="bilinear", align_corners=False)
    lr_np = lr_t.squeeze(0).cpu().numpy()
    return _to_display_image(lr_np)


def _write_scores_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", "id", "psnr", "ssim"])
        writer.writeheader()
        for rank, row in enumerate(sorted(rows, key=lambda item: float(item["psnr"]), reverse=True), start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "id": row["id"],
                    "psnr": f"{float(row['psnr']):.6f}",
                    "ssim": f"{float(row['ssim']):.6f}",
                }
            )


def _plot_examples(rows: list[dict[str, Any]], output_path: Path, title: str, count: int) -> tuple[dict[str, Any], dict[str, Any]]:
    rows_sorted = sorted(rows, key=lambda item: float(item["psnr"]))
    selected = [(False, row) for row in rows_sorted[:count]]
    selected += [(True, row) for row in rows_sorted[-count:][::-1]]

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.1 * n_rows), squeeze=False)
    fig.patch.set_facecolor("white")
    column_titles = ["LR upsampled", "Prediction", "Ground truth", "Absolute error"]
    for col, label in enumerate(column_titles):
        axes[0, col].set_title(label, fontsize=11, weight="bold")

    for row_idx, (is_best, item) in enumerate(selected):
        lr_up = _to_display_image(item["lr_up"])
        pred = _to_display_image(item["pred"])
        gt = _to_display_image(item["gt"])
        error = np.abs(pred - gt)
        label = "BEST" if is_best else "WORST"
        ylabel = f"{label}\n{item['id']}\nPSNR {float(item['psnr']):.2f}\nSSIM {float(item['ssim']):.3f}"
        panels = [lr_up, pred, gt, error]
        cmaps = ["gray", "gray", "gray", "magma"]
        vmaxs = [1.0, 1.0, 1.0, max(0.08, float(np.percentile(error, 99)))]
        for col, (panel, cmap, vmax) in enumerate(zip(panels, cmaps, vmaxs)):
            ax = axes[row_idx, col]
            ax.imshow(panel, cmap=cmap, vmin=0.0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(ylabel, rotation=0, ha="right", va="center", fontsize=9, labelpad=42)

    fig.suptitle(title, fontsize=14, weight="bold", y=0.995)
    fig.tight_layout(rect=(0.03, 0.0, 1.0, 0.985))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return max(rows, key=lambda item: float(item["psnr"])), min(rows, key=lambda item: float(item["psnr"]))


def _collect_internal_rows(entry: dict[str, Any], args: argparse.Namespace, device: torch.device) -> list[dict[str, Any]]:
    split = load_split_file(args.split_file)
    dataset = RestorationTrainDataset(
        gt_dir=args.gt_dir,
        lr_dir=args.lr_dir,
        sample_ids=list(split["val_ids"]),
        patch_size_hr=0,
        scale=2,
        augment=False,
        synthetic_prob=0.0,
        lr_aug_prob=0.0,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model, _ = load_model_from_checkpoint(entry["checkpoint"], device=device)

    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{entry['model_id']} val", leave=False):
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            pred = predict_with_tta(model, lr, use_tta=args.tta).clamp(0.0, 1.0)
            lr_up = F.interpolate(lr, scale_factor=2, mode="bilinear", align_corners=False).clamp(0.0, 1.0)

            pred_np = pred.detach().cpu().numpy()
            gt_np = gt.detach().cpu().numpy()
            lr_up_np = lr_up.detach().cpu().numpy()
            for sample_id, noisy, restored, clean in zip(batch["id"], lr_up_np, pred_np, gt_np):
                pred_img = _to_display_image(restored)
                gt_img = _to_display_image(clean)
                rows.append(
                    {
                        "id": str(sample_id),
                        "psnr": compute_psnr(pred_img, gt_img),
                        "ssim": compute_ssim(pred_img, gt_img),
                        "lr_up": _to_display_image(noisy),
                        "pred": pred_img,
                        "gt": gt_img,
                    }
                )
    return rows


def _collect_local_nafnet_rows(entry: dict[str, Any], args: argparse.Namespace, device: torch.device) -> list[dict[str, Any]]:
    config = load_local_config(entry["config"])
    feature_config = FeatureConfig.from_dict(config["features"])
    _, val_dataset = build_datasets(config, feature_config)
    loader = DataLoader(
        val_dataset,
        batch_size=int(config["val"].get("batch_size", config["train"].get("batch_size", 1))),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_restoration_batch,
    )
    model = build_model_from_config(config).to(device)
    payload = torch.load(entry["checkpoint"], map_location=device)
    state_dict = payload["ema_state"]["ema"] if config["val"].get("use_ema", True) and payload.get("ema_state") else payload["model_state"]
    model.load_state_dict(state_dict)
    model.eval()

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{entry['model_id']} val", leave=False):
            features = batch["features"].to(device, non_blocking=True)
            x_raw = batch["x_raw"].to(device, non_blocking=True)
            pred = model(features, x_raw).clamp(0.0, 1.0)
            for idx, sample_id in enumerate(batch["id"]):
                gt_h, gt_w = batch["gt_shapes"][idx]
                lr_h, lr_w = batch["lr_shapes"][idx]
                pred_img = pred[idx, :, :gt_h, :gt_w].detach().cpu().numpy()
                gt_img = batch["target"][idx, :, :gt_h, :gt_w].detach().cpu().numpy()
                x_raw_img = batch["x_raw"][idx, :, :lr_h, :lr_w].detach().cpu()
                if tuple(x_raw_img.shape[-2:]) != (gt_h, gt_w):
                    x_raw_img = F.interpolate(
                        x_raw_img.unsqueeze(0),
                        size=(gt_h, gt_w),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                lr_up = x_raw_img.numpy()
                pred_disp = _to_display_image(pred_img)
                gt_disp = _to_display_image(gt_img)
                rows.append(
                    {
                        "id": str(sample_id),
                        "psnr": compute_psnr(pred_disp, gt_disp),
                        "ssim": compute_ssim(pred_disp, gt_disp),
                        "lr_up": _to_display_image(lr_up),
                        "pred": pred_disp,
                        "gt": gt_disp,
                    }
                )
    return rows


def _load_grayscale_png(path: Path) -> np.ndarray:
    image = Image.open(path).convert("L")
    return np.asarray(image, dtype=np.float32) / 255.0


def _collect_upstream_rows(entry: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    split = load_split_file(args.split_file)
    vis_dir = Path(entry["visualization_dir"])
    rows: list[dict[str, Any]] = []
    for sample_id in tqdm(split["val_ids"], desc=f"{entry['model_id']} vis", leave=False):
        pred_path = vis_dir / str(sample_id) / f"{sample_id}_{entry['checkpoint_tag']}.png"
        gt_path = vis_dir / str(sample_id) / f"{sample_id}_{entry['checkpoint_tag']}_gt.png"
        if not pred_path.exists() or not gt_path.exists():
            continue
        pred = _load_grayscale_png(pred_path)
        gt = _load_grayscale_png(gt_path)
        lr_up = _load_lr_upsampled(str(sample_id), Path(args.lr_dir), gt.shape)
        rows.append(
            {
                "id": str(sample_id),
                "psnr": compute_psnr(pred, gt),
                "ssim": compute_ssim(pred, gt),
                "lr_up": lr_up,
                "pred": pred,
                "gt": gt,
            }
        )
    return rows


def _mean_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    preds = np.stack([_to_display_image(row["pred"]).astype(np.float32) for row in rows], axis=0)
    targets = np.stack([_to_display_image(row["gt"]).astype(np.float32) for row in rows], axis=0)
    metrics = compute_local_batch_metrics(preds[:, None], targets[:, None])
    return {"mean_psnr": metrics["psnr"], "mean_ssim": metrics["ssim"]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render stored best/worst panels for completed trained models.")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--output-dir", default="outputs/plots/model_best_worst")
    parser.add_argument("--manifest-json", default="outputs/reports/model_best_worst_manifest.json")
    parser.add_argument("--manifest-csv", default="outputs/reports/model_best_worst_manifest.csv")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    for entry in _discover_models():
        model_id = str(entry["model_id"])
        source_type = str(entry["source_type"])
        if source_type == "internal_pt":
            rows = _collect_internal_rows(entry, args, device)
        elif source_type == "local_nafnet":
            rows = _collect_local_nafnet_rows(entry, args, device)
        elif source_type == "upstream_visualization":
            rows = _collect_upstream_rows(entry, args)
        else:
            raise ValueError(f"Unsupported source type: {source_type}")
        if not rows:
            continue

        plot_path = output_dir / f"{model_id}_best_worst.png"
        scores_path = output_dir / f"{model_id}_scores.csv"
        _write_scores_csv(rows, scores_path)
        best_row, worst_row = _plot_examples(rows, plot_path, title=f"{model_id} validation best/worst by PSNR", count=args.count)
        mean_metrics = _mean_metrics(rows)
        manifest_rows.append(
            {
                "model_id": model_id,
                "source_type": source_type,
                "num_examples": len(rows),
                "mean_psnr": round(float(mean_metrics["mean_psnr"]), 6),
                "mean_ssim": round(float(mean_metrics["mean_ssim"]), 6),
                "best_id": str(best_row["id"]),
                "best_psnr": round(float(best_row["psnr"]), 6),
                "best_ssim": round(float(best_row["ssim"]), 6),
                "worst_id": str(worst_row["id"]),
                "worst_psnr": round(float(worst_row["psnr"]), 6),
                "worst_ssim": round(float(worst_row["ssim"]), 6),
                "plot_path": str(plot_path.relative_to(ROOT)),
                "scores_csv": str(scores_path.relative_to(ROOT)),
                "checkpoint": str(entry.get("checkpoint", "")),
                "config": str(entry.get("config", "")),
                "visualization_dir": str(entry.get("visualization_dir", "")),
                "checkpoint_tag": str(entry.get("checkpoint_tag", "")),
            }
        )
        print(
            f"{model_id}: mean_psnr={mean_metrics['mean_psnr']:.4f} "
            f"mean_ssim={mean_metrics['mean_ssim']:.4f} best={best_row['id']} worst={worst_row['id']}"
        )

    manifest_rows.sort(key=lambda row: float(row["mean_psnr"]), reverse=True)

    manifest_json = ROOT / args.manifest_json
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    with manifest_json.open("w") as handle:
        json.dump(manifest_rows, handle, indent=2)

    manifest_csv = ROOT / args.manifest_csv
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    with manifest_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()) if manifest_rows else ["model_id"])
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(row)

    print(f"wrote {manifest_json}")
    print(f"wrote {manifest_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
