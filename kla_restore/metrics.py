from __future__ import annotations

import math

import numpy as np
from skimage.metrics import structural_similarity


def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((data_range**2) / mse)


def compute_ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    return float(structural_similarity(target, pred, data_range=data_range))


def compute_batch_metrics(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    psnr_scores = []
    ssim_scores = []
    for pred, target in zip(preds, targets):
        psnr_scores.append(compute_psnr(pred, target))
        ssim_scores.append(compute_ssim(pred, target))
    return {
        "psnr": float(np.mean(psnr_scores)),
        "ssim": float(np.mean(ssim_scores)),
    }
