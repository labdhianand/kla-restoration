from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def clip01(image: np.ndarray) -> np.ndarray:
    return np.clip(image.astype(np.float32), 0.0, 1.0)


def fit_poisson_gaussian_from_pairs(
    lr_up_images: list[np.ndarray],
    gt_images: list[np.ndarray],
    bins: int = 32,
) -> tuple[float, float]:
    means: list[float] = []
    variances: list[float] = []
    for lr_up, gt in zip(lr_up_images, gt_images):
        lr_up = clip01(lr_up)
        gt = clip01(gt)
        residual = lr_up - gt
        levels = np.linspace(0.0, 1.0, bins + 1, dtype=np.float32)
        for lo, hi in zip(levels[:-1], levels[1:]):
            mask = (gt >= lo) & (gt < hi)
            if int(mask.sum()) < 64:
                continue
            means.append(float(gt[mask].mean()))
            variances.append(float(np.var(residual[mask])))
    if len(means) < 4:
        return 0.025, 0.002
    coeff = np.polyfit(np.asarray(means, dtype=np.float64), np.asarray(variances, dtype=np.float64), deg=1)
    slope = max(float(coeff[0]), 1e-6)
    intercept = max(float(coeff[1]), 1e-8)
    return slope, intercept


def generalized_anscombe_np(image: np.ndarray, gain_slope: float, read_var: float) -> np.ndarray:
    x = clip01(image)
    a = max(float(gain_slope), 1e-8)
    b = max(float(read_var), 0.0)
    return (2.0 / np.sqrt(a)) * np.sqrt(np.maximum(a * x + 0.375 * a * a + b, 1e-12)).astype(np.float32)


def inverse_generalized_anscombe_np(transformed: np.ndarray, gain_slope: float, read_var: float) -> np.ndarray:
    a = max(float(gain_slope), 1e-8)
    b = max(float(read_var), 0.0)
    y = transformed.astype(np.float32)
    restored = (((y * np.sqrt(a) * 0.5) ** 2.0) - 0.375 * a * a - b) / a
    return clip01(restored)


def normalize_np(image: np.ndarray, low: float, high: float) -> np.ndarray:
    denom = max(float(high) - float(low), 1e-6)
    return np.clip((image.astype(np.float32) - float(low)) / denom, 0.0, 1.0)


def denormalize_np(image: np.ndarray, low: float, high: float) -> np.ndarray:
    return image.astype(np.float32) * (float(high) - float(low)) + float(low)


class CPWLNoise2VST(nn.Module):
    """Noise2VST CPWL transform from the paper: monotone y knots plus inverse affine correction."""

    def __init__(self, n_knots: int = 128, z_min: float = 0.0, z_max: float = 1.0) -> None:
        super().__init__()
        if n_knots < 4:
            raise ValueError("n_knots must be >= 4")
        if z_max <= z_min:
            raise ValueError("z_max must be > z_min")
        self.n_knots = int(n_knots)
        knots_x = torch.linspace(float(z_min), float(z_max), self.n_knots)
        self.register_buffer("knots_x", knots_x)

        delta = float(z_max - z_min) / float(self.n_knots - 1)
        theta = torch.empty(self.n_knots, dtype=torch.float32)
        theta[0] = float(z_min)
        theta[1:] = np.log(max(delta, 1e-8))
        self.theta = nn.Parameter(theta)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.zeros(()))

    def y_knots(self) -> torch.Tensor:
        increments = torch.exp(self.theta[1:])
        tail = self.theta[:1] + torch.cumsum(increments, dim=0)
        return torch.cat([self.theta[:1], tail], dim=0)

    @staticmethod
    def _interp(values: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        flat = values.reshape(-1)
        idx = torch.bucketize(flat.contiguous(), xs.contiguous()) - 1
        idx = idx.clamp(0, xs.numel() - 2)
        x0 = xs[idx]
        x1 = xs[idx + 1]
        y0 = ys[idx]
        y1 = ys[idx + 1]
        t = (flat - x0) / (x1 - x0).clamp_min(1e-8)
        out = y0 + t * (y1 - y0)
        return out.reshape_as(values)

    def forward_vst(self, z: torch.Tensor) -> torch.Tensor:
        return self._interp(z, self.knots_x, self.y_knots())

    def inverse_algebraic(self, z: torch.Tensor) -> torch.Tensor:
        return self._interp(z, self.y_knots(), self.knots_x)

    def inverse_vst(self, z: torch.Tensor) -> torch.Tensor:
        return self.inverse_algebraic(z) + self.alpha * z + self.beta

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward_vst(z)


def _gaussian_kernel1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    sigma = max(float(sigma), 0.1)
    radius = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    return kernel


def fixed_gaussian_denoise(x: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    kernel = _gaussian_kernel1d(sigma, x.device, x.dtype)
    channels = x.shape[1]
    pad = kernel.numel() // 2
    kx = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    ky = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    y = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    y = F.conv2d(y, kx, groups=channels)
    y = F.pad(y, (0, 0, pad, pad), mode="reflect")
    y = F.conv2d(y, ky, groups=channels)
    return y


def neighbor_average(x: torch.Tensor) -> torch.Tensor:
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3) / 4.0
    kernel = kernel.repeat(x.shape[1], 1, 1, 1)
    y = F.pad(x, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(y, kernel, groups=x.shape[1])


def blind_spot_denoise(x: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    eta = neighbor_average(x)
    out = torch.empty_like(x)
    yy = torch.arange(x.shape[-2], device=x.device).view(1, 1, -1, 1)
    xx = torch.arange(x.shape[-1], device=x.device).view(1, 1, 1, -1)
    for py in range(2):
        for px in range(2):
            mask = ((yy % 2) == py) & ((xx % 2) == px)
            corrupted = torch.where(mask, eta, x)
            denoised = fixed_gaussian_denoise(corrupted, sigma=sigma)
            out = torch.where(mask, denoised, out)
    return out


@dataclass
class HybridVSTResult:
    gat_norm: np.ndarray
    vst_norm: np.ndarray
    stabilized: np.ndarray
    edge_rgb: np.ndarray
    condition_rgb: np.ndarray


class HybridVSTPreprocessor:
    def __init__(
        self,
        model: CPWLNoise2VST,
        gain_slope: float,
        read_var: float,
        gat_low: float,
        gat_high: float,
        denoiser_sigma: float = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.gain_slope = float(gain_slope)
        self.read_var = float(read_var)
        self.gat_low = float(gat_low)
        self.gat_high = float(gat_high)
        self.denoiser_sigma = float(denoiser_sigma)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "HybridVSTPreprocessor":
        payload = torch.load(path, map_location="cpu")
        model = CPWLNoise2VST(
            n_knots=int(payload["n_knots"]),
            z_min=float(payload["z_min"]),
            z_max=float(payload["z_max"]),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        return cls(
            model=model,
            gain_slope=float(payload["gain_slope"]),
            read_var=float(payload["read_var"]),
            gat_low=float(payload["gat_low"]),
            gat_high=float(payload["gat_high"]),
            denoiser_sigma=float(payload.get("denoiser_sigma", 1.0)),
            device=device,
        )

    def process(self, image: np.ndarray, canny_low: int = 80, canny_high: int = 180) -> HybridVSTResult:
        gat = generalized_anscombe_np(image, self.gain_slope, self.read_var)
        gat_norm = normalize_np(gat, self.gat_low, self.gat_high)
        tensor = torch.from_numpy(gat_norm).to(self.device).view(1, 1, *gat_norm.shape)
        with torch.no_grad():
            vst = self.model.forward_vst(tensor)
            visible = fixed_gaussian_denoise(vst, sigma=self.denoiser_sigma)
            inv_norm = self.model.inverse_vst(visible).clamp(0.0, 1.0)
        vst_norm = vst.squeeze().detach().cpu().numpy().astype(np.float32)
        inv_gat = denormalize_np(inv_norm.squeeze().detach().cpu().numpy(), self.gat_low, self.gat_high)
        stabilized = inverse_generalized_anscombe_np(inv_gat, self.gain_slope, self.read_var)
        edge_u8 = cv2.Canny((clip01(stabilized) * 255.0).round().astype(np.uint8), canny_low, canny_high)
        edge = edge_u8.astype(np.float32) / 255.0
        local_mean = cv2.blur(clip01(stabilized), (7, 7))
        local_sq = cv2.blur(clip01(stabilized) ** 2.0, (7, 7))
        local_var = np.log1p(np.maximum(local_sq - local_mean * local_mean, 0.0) * 64.0)
        local_var = local_var / max(float(np.percentile(local_var, 99.0)), 1e-6)
        condition = np.stack([edge, clip01(vst_norm), clip01(local_var)], axis=2).astype(np.float32)
        edge_rgb = np.repeat((edge_u8[..., None]), 3, axis=2).astype(np.uint8)
        return HybridVSTResult(
            gat_norm=clip01(gat_norm),
            vst_norm=clip01(vst_norm),
            stabilized=clip01(stabilized),
            edge_rgb=edge_rgb,
            condition_rgb=clip01(condition),
        )
