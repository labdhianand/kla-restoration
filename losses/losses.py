from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    gauss = torch.exp(-(coords.square()) / (2 * sigma * sigma))
    gauss = gauss / gauss.sum().clamp_min(1e-6)
    window = torch.outer(gauss, gauss)
    return window.view(1, 1, window_size, window_size)


def ssim_map(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    channels = pred.shape[1]
    window = _gaussian_window(window_size, sigma, pred.device, pred.dtype).repeat(channels, 1, 1, 1)
    mu_x = F.conv2d(pred, window, padding=window_size // 2, groups=channels)
    mu_y = F.conv2d(target, window, padding=window_size // 2, groups=channels)
    mu_x2 = mu_x.square()
    mu_y2 = mu_y.square()
    mu_xy = mu_x * mu_y
    sigma_x2 = F.conv2d(pred * pred, window, padding=window_size // 2, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(target * target, window, padding=window_size // 2, groups=channels) - mu_y2
    sigma_xy = F.conv2d(pred * target, window, padding=window_size // 2, groups=channels) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return numerator / denominator.clamp_min(1e-6)


def gradient_map(image: torch.Tensor, mode: str = "scharr") -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "scharr":
        kernel_x = image.new_tensor([[3.0, 0.0, -3.0], [10.0, 0.0, -10.0], [3.0, 0.0, -3.0]]) / 16.0
        kernel_y = image.new_tensor([[3.0, 10.0, 3.0], [0.0, 0.0, 0.0], [-3.0, -10.0, -3.0]]) / 16.0
    else:
        kernel_x = image.new_tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) / 4.0
        kernel_y = image.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) / 4.0
    kernel_x = kernel_x.view(1, 1, 3, 3).repeat(image.shape[1], 1, 1, 1)
    kernel_y = kernel_y.view(1, 1, 3, 3).repeat(image.shape[1], 1, 1, 1)
    grad_x = F.conv2d(image, kernel_x, padding=1, groups=image.shape[1])
    grad_y = F.conv2d(image, kernel_y, padding=1, groups=image.shape[1])
    return grad_x, grad_y


@dataclass
class LossWeights:
    l1: float = 1.0
    ssim: float = 0.2
    gradient: float = 0.1
    fft: float = 0.1


class RestorationLoss(nn.Module):
    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.2,
        gradient_weight: float = 0.1,
        fft_weight: float = 0.1,
        gradient_mode: str = "scharr",
    ) -> None:
        super().__init__()
        self.weights = LossWeights(l1=l1_weight, ssim=ssim_weight, gradient=gradient_weight, fft=fft_weight)
        self.gradient_mode = gradient_mode

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        l1 = F.l1_loss(pred, target)
        ssim_loss = 1.0 - ssim_map(pred, target).mean()

        grad_pred = gradient_map(pred, self.gradient_mode)
        grad_target = gradient_map(target, self.gradient_mode)
        gradient_loss = 0.5 * (F.l1_loss(grad_pred[0], grad_target[0]) + F.l1_loss(grad_pred[1], grad_target[1]))

        pred_fft = torch.fft.rfft2(pred, norm="ortho")
        target_fft = torch.fft.rfft2(target, norm="ortho")
        fft_loss = F.l1_loss(torch.abs(pred_fft), torch.abs(target_fft))

        total = (
            self.weights.l1 * l1
            + self.weights.ssim * ssim_loss
            + self.weights.gradient * gradient_loss
            + self.weights.fft * fft_loss
        )
        return total, {
            "loss": float(total.detach()),
            "l1": float(l1.detach()),
            "ssim": float(ssim_loss.detach()),
            "gradient": float(gradient_loss.detach()),
            "fft": float(fft_loss.detach()),
        }
