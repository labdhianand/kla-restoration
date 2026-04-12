#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import sobel, uniform_filter
from scipy.stats import kurtosis, skew
from skimage.transform import resize
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import classify_image_bucket, load_split_file


def _local_mean_var(image: np.ndarray, window: int = 7) -> tuple[np.ndarray, np.ndarray]:
    local_mean = uniform_filter(image, size=window, mode="nearest")
    local_sq_mean = uniform_filter(image * image, size=window, mode="nearest")
    local_var = np.clip(local_sq_mean - local_mean * local_mean, 0.0, None)
    return local_mean.astype(np.float32), local_var.astype(np.float32)


def _plot_one(sample_id: str, gt: np.ndarray, lr: np.ndarray, out_path: Path) -> dict[str, object]:
    down = resize(
        gt,
        (gt.shape[0] // 2, gt.shape[1] // 2),
        order=3,
        anti_aliasing=True,
        preserve_range=True,
    ).astype(np.float32)
    residual = (lr - down).astype(np.float32)

    local_mean, local_var = _local_mean_var(lr)
    grad_x = sobel(lr, axis=1, mode="nearest").astype(np.float32) / 8.0
    grad_y = sobel(lr, axis=0, mode="nearest").astype(np.float32) / 8.0
    grad_mag = np.hypot(grad_x, grad_y)
    mask = grad_mag <= np.quantile(grad_mag, 0.35)
    means = local_mean[mask].reshape(-1)
    variances = local_var[mask].reshape(-1)

    if means.size >= 16:
        A = np.stack([means, np.ones_like(means)], axis=1)
        coeffs, _, _, _ = np.linalg.lstsq(A, variances, rcond=None)
        slope = float(max(coeffs[0], 1e-6))
        intercept = float(max(coeffs[1], 1e-6))
    else:
        slope = 0.0
        intercept = float(max(variances.mean(), 1e-6)) if variances.size else 0.0

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()

    axes[0].hist(gt.reshape(-1), bins=128, color="#355C7D", alpha=0.9, density=True)
    axes[0].set_title("GT intensity")
    axes[0].set_xlim(0, 1)

    axes[1].hist(lr.reshape(-1), bins=128, color="#C06C84", alpha=0.9, density=True)
    axes[1].set_title("LR intensity")
    axes[1].set_xlim(0, 1)

    axes[2].hist(residual.reshape(-1), bins=160, color="#6C5B7B", alpha=0.9, density=True)
    axes[2].set_title(
        f"LR - bicubic(GT)\nstd={residual.std():.4f} skew={skew(residual.reshape(-1), bias=False):.3f} "
        f"kurt={kurtosis(residual.reshape(-1), fisher=True, bias=False):.3f}"
    )

    if means.size:
        order = np.argsort(means)
        means_sorted = means[order]
        vars_sorted = variances[order]
        chunks = [chunk for chunk in np.array_split(np.arange(means_sorted.size), 48) if len(chunk) > 0]
        mx = np.array([means_sorted[idx].mean() for idx in chunks], dtype=np.float32)
        vy = np.array([vars_sorted[idx].mean() for idx in chunks], dtype=np.float32)
        axes[3].plot(mx, vy, "o", ms=3, alpha=0.75, color="#2A9D8F", label="binned local stats")
        line_x = np.linspace(float(mx.min()), float(mx.max()), 200)
        axes[3].plot(
            line_x,
            slope * line_x + intercept,
            color="#E76F51",
            lw=2,
            label=f"var={slope:.4f}*mean+{intercept:.4f}",
        )
        axes[3].legend(fontsize=8)

    bucket = classify_image_bucket(lr)
    axes[3].set_title(f"Local mean-variance\nbucket={bucket}")
    axes[3].set_xlabel("local mean")
    axes[3].set_ylabel("local variance")

    for ax in axes:
        ax.grid(alpha=0.15)

    fig.suptitle(f"Per-image degradation histogram: {sample_id}", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        "id": sample_id,
        "bucket": bucket,
        "gt_mean": float(gt.mean()),
        "lr_mean": float(lr.mean()),
        "residual_std": float(residual.std()),
        "residual_skew": float(skew(residual.reshape(-1), bias=False)),
        "residual_kurtosis_excess": float(kurtosis(residual.reshape(-1), fisher=True, bias=False)),
        "pg_gain_slope": slope,
        "pg_read_std": float(intercept**0.5),
        "plot_path": str(out_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate per-image histogram plots for paired GT/LR samples.")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--split-section", default="val_ids")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--output-dir", default="outputs/plots/per_image_histograms")
    parser.add_argument("--summary-json", default="outputs/reports/per_image_histograms_summary.json")
    args = parser.parse_args()

    if args.sample_id:
        sample_ids = [str(item) for item in args.sample_id]
    else:
        split = load_split_file(args.split_file)
        sample_ids = [str(item) for item in split[args.split_section]]
        if args.max_samples > 0:
            sample_ids = sample_ids[: args.max_samples]

    gt_dir = Path(args.gt_dir)
    lr_dir = Path(args.lr_dir)
    output_dir = Path(args.output_dir)
    rows: list[dict[str, object]] = []

    for sample_id in tqdm(sample_ids, desc="per-image histograms"):
        gt = np.load(gt_dir / f"{sample_id}.npy").astype(np.float32)
        lr = np.load(lr_dir / f"{sample_id}.npy").astype(np.float32)
        rows.append(_plot_one(sample_id, gt, lr, output_dir / f"{sample_id}.png"))

    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"rows": rows}, indent=2))
    print(f"wrote {output_dir}")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
