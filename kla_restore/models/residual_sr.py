from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResidualSR(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        features: int = 64,
        num_blocks: int = 12,
        scale: int = 2,
        filter_bank: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.expects_filter_bank = list(filter_bank or [])
        self.head = nn.Conv2d(in_channels, features, kernel_size=3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(features) for _ in range(num_blocks)])
        self.body_tail = nn.Conv2d(features, features, kernel_size=3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(features, features * scale * scale, kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.GELU(),
            nn.Conv2d(features, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        feat = self.head(x)
        residual = self.body_tail(self.body(feat))
        feat = feat + residual
        correction = self.upsample(feat)
        return base + correction
