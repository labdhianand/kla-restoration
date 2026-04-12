#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import RestorationTrainDataset, load_split_file
from kla_restore.metrics import compute_psnr, compute_ssim
from kla_restore.inference import predict_with_tta
from kla_restore.utils import load_model_from_checkpoint


def _collect_scores(args: argparse.Namespace) -> list[dict[str, object]]:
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
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, _ = load_model_from_checkpoint(args.checkpoint, device=device)

    rows: list[dict[str, object]] = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="scoring val examples"):
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            pred = predict_with_tta(model, lr, use_tta=args.tta).clamp(0.0, 1.0)
            lr_up = F.interpolate(lr, scale_factor=2, mode="bilinear", align_corners=False).clamp(0.0, 1.0)

            pred_np = pred.cpu().numpy()[:, 0].astype(np.float32)
            gt_np = gt.cpu().numpy()[:, 0].astype(np.float32)
            lr_up_np = lr_up.cpu().numpy()[:, 0].astype(np.float32)
            for sample_id, noisy, restored, clean in zip(batch["id"], lr_up_np, pred_np, gt_np):
                psnr = compute_psnr(restored, clean)
                ssim = compute_ssim(restored, clean)
                rows.append(
                    {
                        "id": str(sample_id),
                        "psnr": psnr,
                        "ssim": ssim,
                        "lr_up": noisy,
                        "pred": restored,
                        "gt": clean,
                    }
                )
    return rows


def _write_scores_csv(rows: list[dict[str, object]], output_csv: Path) -> None:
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


def _plot_examples(rows: list[dict[str, object]], output_path: Path, count: int) -> None:
    rows_sorted = sorted(rows, key=lambda item: float(item["psnr"]))
    selected = [(False, row) for row in rows_sorted[:count]]
    selected += [(True, row) for row in rows_sorted[-count:][::-1]]

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.1 * n_rows), squeeze=False)
    fig.patch.set_facecolor("white")
    column_titles = ["NoisyLR upsampled", "Restored", "Ground truth", "Absolute error"]
    for col, title in enumerate(column_titles):
        axes[0, col].set_title(title, fontsize=11, weight="bold")

    for row_idx, (is_best, item) in enumerate(selected):
        noisy = item["lr_up"]
        pred = item["pred"]
        gt = item["gt"]
        error = np.abs(pred - gt)
        label = "BEST" if is_best else "WORST"
        ylabel = f"{label}\n{item['id']}\nPSNR {float(item['psnr']):.2f}\nSSIM {float(item['ssim']):.3f}"

        panels = [noisy, pred, gt, error]
        cmaps = ["gray", "gray", "gray", "magma"]
        vmaxs = [1.0, 1.0, 1.0, max(0.08, float(np.percentile(error, 99)))]
        for col, (panel, cmap, vmax) in enumerate(zip(panels, cmaps, vmaxs)):
            ax = axes[row_idx, col]
            ax.imshow(panel, cmap=cmap, vmin=0.0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(ylabel, rotation=0, ha="right", va="center", fontsize=9, labelpad=42)

    fig.suptitle("Validation best/worst cases ranked by restored-image PSNR", fontsize=14, weight="bold", y=0.995)
    fig.tight_layout(rect=(0.03, 0.0, 1.0, 0.985))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot best and worst validation restoration examples.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--output", default="outputs/plots/best_worst_examples.png")
    parser.add_argument("--scores-csv", default="outputs/plots/val_scores.csv")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    rows = _collect_scores(args)
    _write_scores_csv(rows, Path(args.scores_csv))
    _plot_examples(rows, Path(args.output), count=args.count)
    best = max(rows, key=lambda item: float(item["psnr"]))
    worst = min(rows, key=lambda item: float(item["psnr"]))
    print(f"wrote plot: {args.output}")
    print(f"wrote scores: {args.scores_csv}")
    print(f"best: {best['id']} psnr={float(best['psnr']):.3f} ssim={float(best['ssim']):.4f}")
    print(f"worst: {worst['id']} psnr={float(worst['psnr']):.3f} ssim={float(worst['ssim']):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
