from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from kla_restore.utils import extract_aux_prediction, extract_image_prediction


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps**2))


class L1ImageLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(pred, target)


class EdgeOperators(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) / 4.0
        sobel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) / 4.0
        lap_kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("lap_kernel", lap_kernel.view(1, 1, 3, 3))

    def _expand(self, kernel: torch.Tensor, channels: int) -> torch.Tensor:
        return kernel.expand(channels, 1, kernel.shape[-2], kernel.shape[-1])

    def gradients(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        channels = image.shape[1]
        grad_x = F.conv2d(image, self._expand(self.sobel_x, channels), padding=1, groups=channels)
        grad_y = F.conv2d(image, self._expand(self.sobel_y, channels), padding=1, groups=channels)
        return grad_x, grad_y

    def laplacian(self, image: torch.Tensor) -> torch.Tensor:
        channels = image.shape[1]
        return F.conv2d(image, self._expand(self.lap_kernel, channels), padding=1, groups=channels)

    def edge_magnitude(self, image: torch.Tensor) -> torch.Tensor:
        grad_x, grad_y = self.gradients(image)
        magnitude = torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)
        flat = magnitude.flatten(start_dim=2)
        scale = flat.mean(dim=-1, keepdim=True) + 2.0 * flat.std(dim=-1, keepdim=True, unbiased=False) + 1e-6
        return torch.clamp((flat / scale).view_as(magnitude), 0.0, 1.0)


class GradientLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ops = EdgeOperators()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_gx, pred_gy = self.ops.gradients(pred)
        target_gx, target_gy = self.ops.gradients(target)
        return F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)


class LaplacianLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ops = EdgeOperators()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_lap = self.ops.laplacian(pred)
        target_lap = self.ops.laplacian(target)
        return F.l1_loss(pred_lap, target_lap)


class FrequencyLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_fft = torch.fft.rfft2(pred, norm="ortho")
        target_fft = torch.fft.rfft2(target, norm="ortho")
        pred_mag = torch.log1p(torch.abs(pred_fft))
        target_mag = torch.log1p(torch.abs(target_fft))
        return F.l1_loss(pred_mag, target_mag)


class SSIMLoss(nn.Module):
    def __init__(self, window_size: int = 11, sigma: float = 1.5) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.register_buffer("window", self._create_window(window_size, sigma))

    @staticmethod
    def _create_window(window_size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        gauss = torch.exp(-(coords**2) / (2 * sigma**2))
        gauss = gauss / gauss.sum()
        window_2d = torch.outer(gauss, gauss)
        return window_2d.view(1, 1, window_size, window_size)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        channels = pred.shape[1]
        window = self.window.expand(channels, 1, self.window_size, self.window_size)

        mu_pred = F.conv2d(pred, window, padding=self.window_size // 2, groups=channels)
        mu_target = F.conv2d(target, window, padding=self.window_size // 2, groups=channels)

        mu_pred_sq = mu_pred.pow(2)
        mu_target_sq = mu_target.pow(2)
        mu_pred_target = mu_pred * mu_target

        sigma_pred_sq = F.conv2d(pred * pred, window, padding=self.window_size // 2, groups=channels) - mu_pred_sq
        sigma_target_sq = (
            F.conv2d(target * target, window, padding=self.window_size // 2, groups=channels) - mu_target_sq
        )
        sigma_pred_target = (
            F.conv2d(pred * target, window, padding=self.window_size // 2, groups=channels) - mu_pred_target
        )

        c1 = 0.01**2
        c2 = 0.03**2
        ssim_map = ((2 * mu_pred_target + c1) * (2 * sigma_pred_target + c2)) / (
            (mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2) + 1e-8
        )
        return 1.0 - ssim_map.mean()


class MSSSIMLoss(nn.Module):
    def __init__(self, scales: tuple[int, ...] = (1, 2, 4)) -> None:
        super().__init__()
        self.scales = scales
        self.ssim = SSIMLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = []
        current_pred = pred
        current_target = target
        for idx, _ in enumerate(self.scales):
            losses.append(self.ssim(current_pred, current_target))
            if idx < len(self.scales) - 1:
                current_pred = F.avg_pool2d(current_pred, kernel_size=2, stride=2, ceil_mode=True)
                current_target = F.avg_pool2d(current_target, kernel_size=2, stride=2, ceil_mode=True)
        return torch.stack(losses).mean()


class CombinedLoss(nn.Module):
    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        l1_weight: float = 0.0,
        ssim_weight: float = 0.0,
        ms_ssim_weight: float = 0.0,
        gradient_weight: float = 0.0,
        laplacian_weight: float = 0.0,
        frequency_weight: float = 0.0,
        edge_aux_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.charbonnier_weight = charbonnier_weight
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.ms_ssim_weight = ms_ssim_weight
        self.gradient_weight = gradient_weight
        self.laplacian_weight = laplacian_weight
        self.frequency_weight = frequency_weight
        self.edge_aux_weight = edge_aux_weight

        self.charbonnier = CharbonnierLoss()
        self.l1 = L1ImageLoss()
        self.ssim = SSIMLoss()
        self.ms_ssim = MSSSIMLoss()
        self.gradient = GradientLoss()
        self.laplacian = LaplacianLoss()
        self.frequency = FrequencyLoss()
        self.edge_ops = EdgeOperators()

    def forward(self, pred_output: torch.Tensor | dict[str, torch.Tensor], target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        pred = extract_image_prediction(pred_output)
        total = pred.new_tensor(0.0)
        stats: dict[str, float] = {}

        if self.charbonnier_weight > 0:
            loss = self.charbonnier(pred, target)
            total = total + self.charbonnier_weight * loss
            stats["charbonnier"] = float(loss.detach())

        if self.l1_weight > 0:
            loss = self.l1(pred, target)
            total = total + self.l1_weight * loss
            stats["l1"] = float(loss.detach())

        if self.ssim_weight > 0:
            loss = self.ssim(pred, target)
            total = total + self.ssim_weight * loss
            stats["ssim_loss"] = float(loss.detach())

        if self.ms_ssim_weight > 0:
            loss = self.ms_ssim(pred, target)
            total = total + self.ms_ssim_weight * loss
            stats["ms_ssim_loss"] = float(loss.detach())

        if self.gradient_weight > 0:
            loss = self.gradient(pred, target)
            total = total + self.gradient_weight * loss
            stats["gradient_loss"] = float(loss.detach())

        if self.laplacian_weight > 0:
            loss = self.laplacian(pred, target)
            total = total + self.laplacian_weight * loss
            stats["laplacian_loss"] = float(loss.detach())

        if self.frequency_weight > 0:
            loss = self.frequency(pred, target)
            total = total + self.frequency_weight * loss
            stats["frequency_loss"] = float(loss.detach())

        if self.edge_aux_weight > 0:
            edge_pred = extract_aux_prediction(pred_output, "edge")
            if edge_pred is not None:
                target_edge = self.edge_ops.edge_magnitude(target)
                loss = F.l1_loss(torch.sigmoid(edge_pred), target_edge)
                total = total + self.edge_aux_weight * loss
                stats["edge_aux_loss"] = float(loss.detach())

        stats["loss"] = float(total.detach())
        return total, stats
