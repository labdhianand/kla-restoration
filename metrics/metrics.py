from __future__ import annotations

import numpy as np
import torch

from losses.losses import ssim_map


def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def compute_fft_error(pred: np.ndarray, target: np.ndarray) -> float:
    pred_fft = np.abs(np.fft.rfft2(pred, axes=(-2, -1), norm="ortho"))
    target_fft = np.abs(np.fft.rfft2(target, axes=(-2, -1), norm="ortho"))
    return float(np.mean(np.abs(pred_fft - target_fft)))


def compute_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    pred_t = torch.from_numpy(pred.astype(np.float32))
    target_t = torch.from_numpy(target.astype(np.float32))
    if pred_t.ndim == 2:
        pred_t = pred_t.unsqueeze(0).unsqueeze(0)
        target_t = target_t.unsqueeze(0).unsqueeze(0)
    elif pred_t.ndim == 3:
        pred_t = pred_t.unsqueeze(0)
        target_t = target_t.unsqueeze(0)
    return float(ssim_map(pred_t, target_t).mean().item())


def compute_batch_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shapes differ: {pred.shape} vs {target.shape}")
    n = pred.shape[0]
    psnr_values = []
    ssim_values = []
    mae_values = []
    fft_values = []
    for idx in range(n):
        psnr_values.append(compute_psnr(pred[idx], target[idx]))
        ssim_values.append(compute_ssim(pred[idx], target[idx]))
        mae_values.append(compute_mae(pred[idx], target[idx]))
        fft_values.append(compute_fft_error(pred[idx], target[idx]))
    return {
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "mae": float(np.mean(mae_values)),
        "fft_error": float(np.mean(fft_values)),
    }
