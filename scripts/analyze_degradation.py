#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import sobel, uniform_filter
from scipy.stats import kurtosis, skew
from skimage.transform import resize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import load_split_file


def _local_mean_var(image: np.ndarray, window: int = 7) -> tuple[np.ndarray, np.ndarray]:
    local_mean = uniform_filter(image, size=window, mode="nearest")
    local_sq_mean = uniform_filter(image * image, size=window, mode="nearest")
    local_var = np.clip(local_sq_mean - local_mean * local_mean, 0.0, None)
    return local_mean, local_var


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate downsampling and noise statistics from paired GT/LR data.")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--split-section", default="train_ids")
    parser.add_argument("--max-samples", type=int, default=512)
    parser.add_argument("--output-json", default="outputs/reports/degradation_analysis.json")
    args = parser.parse_args()

    split = load_split_file(args.split_file)
    sample_ids = list(split[args.split_section])[: args.max_samples]
    gt_dir = Path(args.gt_dir)
    lr_dir = Path(args.lr_dir)

    candidates = []
    for pre_sigma in (0.0, 0.3, 0.6, 0.9):
        for order, name in ((0, "nearest"), (1, "bilinear"), (3, "bicubic")):
            for post_sigma in (0.0, 0.2, 0.4):
                candidates.append((pre_sigma, order, name, post_sigma))

    candidate_rows: list[dict[str, float | str]] = []
    for pre_sigma, order, kernel, post_sigma in candidates:
        mse = 0.0
        for sample_id in sample_ids:
            gt = np.load(gt_dir / f"{sample_id}.npy").astype(np.float32)
            lr = np.load(lr_dir / f"{sample_id}.npy").astype(np.float32)
            down = resize(
                gt,
                (gt.shape[0] // 2, gt.shape[1] // 2),
                order=order,
                anti_aliasing=order > 0,
                preserve_range=True,
            ).astype(np.float32)
            if pre_sigma > 0:
                from scipy.ndimage import gaussian_filter

                gt_blur = gaussian_filter(gt, sigma=pre_sigma)
                down = resize(
                    gt_blur,
                    (gt.shape[0] // 2, gt.shape[1] // 2),
                    order=order,
                    anti_aliasing=order > 0,
                    preserve_range=True,
                ).astype(np.float32)
            if post_sigma > 0:
                from scipy.ndimage import gaussian_filter

                down = gaussian_filter(down, sigma=post_sigma)
            mse += float(np.mean((lr - down) ** 2))
        candidate_rows.append(
            {
                "pre_sigma": float(pre_sigma),
                "kernel": kernel,
                "post_sigma": float(post_sigma),
                "mse": mse / max(len(sample_ids), 1),
            }
        )

    candidate_rows.sort(key=lambda row: row["mse"])
    best = candidate_rows[0]

    residuals = []
    means = []
    variances = []
    clip_lo = 0
    clip_hi = 0
    total = 0
    for sample_id in sample_ids:
        gt = np.load(gt_dir / f"{sample_id}.npy").astype(np.float32)
        lr = np.load(lr_dir / f"{sample_id}.npy").astype(np.float32)
        down = resize(
            gt,
            (gt.shape[0] // 2, gt.shape[1] // 2),
            order=3,
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)
        residual = (lr - down).astype(np.float32)
        residuals.append(residual.reshape(-1))
        total += lr.size
        clip_lo += int((lr <= 0.0).sum())
        clip_hi += int((lr >= 1.0).sum())

        local_mean, local_var = _local_mean_var(lr)
        grad_x = sobel(lr, axis=1, mode="nearest").astype(np.float32) / 8.0
        grad_y = sobel(lr, axis=0, mode="nearest").astype(np.float32) / 8.0
        grad_mag = np.hypot(grad_x, grad_y)
        mask = grad_mag <= np.quantile(grad_mag, 0.35)
        means.append(local_mean[mask].reshape(-1))
        variances.append(local_var[mask].reshape(-1))

    residuals_np = np.concatenate(residuals, axis=0)
    means_np = np.concatenate(means, axis=0)
    variances_np = np.concatenate(variances, axis=0)
    A = np.stack([means_np, np.ones_like(means_np)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(A, variances_np, rcond=None)
    slope = float(max(coeffs[0], 1e-6))
    intercept = float(max(coeffs[1], 1e-6))

    report = {
        "samples": len(sample_ids),
        "best_downsampling_match": best,
        "noise_residual": {
            "mean": float(residuals_np.mean()),
            "std": float(residuals_np.std()),
            "skew": float(skew(residuals_np, bias=False)),
            "kurtosis_excess": float(kurtosis(residuals_np, fisher=True, bias=False)),
            "clip_lo_frac": clip_lo / max(total, 1),
            "clip_hi_frac": clip_hi / max(total, 1),
        },
        "poisson_gaussian_fit": {
            "gain_slope": slope,
            "read_var_intercept": intercept,
            "read_std": float(np.sqrt(intercept)),
        },
        "top_candidates": candidate_rows[:10],
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
