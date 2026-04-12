from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseUpsampler(nn.Module):
    def __init__(self, out_channels: int, scale_factor: int, mode: str = "bicubic") -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.scale_factor = int(scale_factor)
        self.mode = str(mode).lower()
        if self.mode not in {"nearest", "bilinear", "bicubic", "hybrid"}:
            raise ValueError(f"Unsupported base upsampling mode: {mode}")

        if self.mode == "hybrid":
            branch_channels = self.out_channels * 4
            self.mix = nn.Conv2d(branch_channels, self.out_channels, kernel_size=1, bias=True)
            nn.init.zeros_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)
            with torch.no_grad():
                for channel in range(self.out_channels):
                    # Start from bicubic so the hybrid base is safe at initialization.
                    self.mix.weight[channel, 2 * self.out_channels + channel, 0, 0] = 1.0
        else:
            self.mix = None

    def _interp(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "nearest":
            return F.interpolate(x, scale_factor=self.scale_factor, mode=mode)
        return F.interpolate(x, scale_factor=self.scale_factor, mode=mode, align_corners=False)

    @staticmethod
    def _sharpen(x: torch.Tensor) -> torch.Tensor:
        blurred = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        return x + 0.25 * (x - blurred)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        raw = x_raw[:, : self.out_channels]
        if self.scale_factor == 1:
            return raw
        if self.mode != "hybrid":
            return self._interp(raw, self.mode)

        nearest = self._interp(raw, "nearest")
        bilinear = self._interp(raw, "bilinear")
        bicubic = self._interp(raw, "bicubic")
        sharp = self._sharpen(bicubic)
        return self.mix(torch.cat([nearest, bilinear, bicubic, sharp], dim=1))
