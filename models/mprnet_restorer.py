from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base_upsampler import BaseUpsampler
from utils.padding import crop_to_shape, pad_tensor_to_multiple


class CAB(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(x)
        return x + y * self.ca(y)


class UNetBranch(nn.Module):
    def __init__(self, in_channels: int, width: int, num_blocks: int) -> None:
        super().__init__()
        self.shallow = nn.Conv2d(in_channels, width, kernel_size=3, padding=1)
        self.encoder1 = nn.Sequential(*[CAB(width) for _ in range(num_blocks)])
        self.down1 = nn.Conv2d(width, width * 2, kernel_size=2, stride=2)
        self.encoder2 = nn.Sequential(*[CAB(width * 2) for _ in range(num_blocks)])
        self.down2 = nn.Conv2d(width * 2, width * 4, kernel_size=2, stride=2)
        self.latent = nn.Sequential(*[CAB(width * 4) for _ in range(num_blocks)])
        self.up2 = nn.Sequential(nn.Conv2d(width * 4, width * 8, kernel_size=1), nn.PixelShuffle(2))
        self.decoder2 = nn.Sequential(*[CAB(width * 2) for _ in range(num_blocks)])
        self.up1 = nn.Sequential(nn.Conv2d(width * 2, width * 4, kernel_size=1), nn.PixelShuffle(2))
        self.decoder1 = nn.Sequential(*[CAB(width) for _ in range(num_blocks)])
        self.refine = nn.Sequential(*[CAB(width) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(width, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.encoder1(self.shallow(x))
        x2 = self.encoder2(self.down1(x1))
        x3 = self.latent(self.down2(x2))
        x = self.up2(x3) + x2
        x = self.decoder2(x)
        x = self.up1(x) + x1
        x = self.decoder1(x)
        x = self.refine(x)
        return self.tail(x)


class MPRNetRestorer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        width: int = 48,
        num_blocks: int = 4,
        stages: int = 3,
        pad_multiple: int = 16,
        scale_factor: int = 1,
        base_interp_mode: str = "bilinear",
    ) -> None:
        super().__init__()
        if out_channels != 1:
            raise ValueError("MPRNetRestorer currently supports grayscale output only")
        self.out_channels = out_channels
        self.pad_multiple = int(pad_multiple)
        self.scale_factor = int(scale_factor)
        self.stages = nn.ModuleList([UNetBranch(in_channels + out_channels, width, num_blocks) for _ in range(stages)])
        self.base_upsampler = BaseUpsampler(out_channels=self.out_channels, scale_factor=self.scale_factor, mode=base_interp_mode)

    def forward(self, features: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        input_h, input_w = features.shape[-2:]
        features, pads = pad_tensor_to_multiple(features, self.pad_multiple, mode="reflect")
        x_raw, _ = pad_tensor_to_multiple(x_raw, self.pad_multiple, mode="reflect")
        base = self.base_upsampler(x_raw)

        pred = base
        resized_features = features if self.scale_factor == 1 else F.interpolate(features, scale_factor=self.scale_factor, mode="bilinear", align_corners=False)
        for stage in self.stages:
            correction = stage(torch.cat([resized_features, pred], dim=1))
            pred = pred + correction

        target_shape = (input_h * self.scale_factor, input_w * self.scale_factor)
        if self.scale_factor > 1:
            scaled_pads = tuple(pad * self.scale_factor for pad in pads)
            return crop_to_shape(pred, target_shape, pads=scaled_pads)
        return crop_to_shape(pred, target_shape, pads=pads)
