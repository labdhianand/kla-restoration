from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base_upsampler import BaseUpsampler
from utils.padding import crop_to_shape, pad_tensor_to_multiple


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, channels: int, dropout_rate: float = 0.0, ffn_expansion: float = 2.0) -> None:
        super().__init__()
        dw_channels = channels * 2
        ffn_channels = int(channels * ffn_expansion) * 2
        self.norm1 = LayerNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, dw_channels, kernel_size=1)
        self.dwconv = nn.Conv2d(dw_channels, dw_channels, kernel_size=3, padding=1, groups=dw_channels)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_channels // 2, dw_channels // 2, kernel_size=1))
        self.pw2 = nn.Conv2d(dw_channels // 2, channels, kernel_size=1)
        self.dropout1 = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, ffn_channels, kernel_size=1)
        self.ffn_sg = SimpleGate()
        self.ffn2 = nn.Conv2d(ffn_channels // 2, channels, kernel_size=1)
        self.dropout2 = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = self.pw1(x)
        x = self.dwconv(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.pw2(x)
        x = self.dropout1(x)
        y = residual + x * self.beta

        x = self.norm2(y)
        x = self.ffn1(x)
        x = self.ffn_sg(x)
        x = self.ffn2(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Conv2d(channels, channels * 2, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels * 2, kernel_size=1), nn.PixelShuffle(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


@dataclass
class NAFNetSpec:
    width: int = 48
    encoder_blocks: tuple[int, ...] = (2, 2, 4, 8)
    decoder_blocks: tuple[int, ...] = (2, 2, 4, 8)
    middle_blocks: int = 8
    dropout_rate: float = 0.0
    pad_multiple: int = 16
    scale_factor: int = 1


class NAFNetRestorer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        width: int = 48,
        encoder_blocks: list[int] | tuple[int, ...] = (2, 2, 4, 8),
        decoder_blocks: list[int] | tuple[int, ...] = (2, 2, 4, 8),
        middle_blocks: int = 8,
        dropout_rate: float = 0.0,
        pad_multiple: int = 16,
        scale_factor: int = 1,
        base_interp_mode: str = "bicubic",
    ) -> None:
        super().__init__()
        if len(encoder_blocks) != len(decoder_blocks):
            raise ValueError("encoder_blocks and decoder_blocks must have the same length")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.pad_multiple = int(pad_multiple)
        self.scale_factor = int(scale_factor)
        self.base_interp_mode = str(base_interp_mode).lower()
        if self.base_interp_mode not in {"nearest", "bilinear", "bicubic"}:
            if self.base_interp_mode != "hybrid":
                raise ValueError(f"Unsupported base_interp_mode: {base_interp_mode}")

        self.intro = nn.Conv2d(in_channels, width, kernel_size=3, padding=1)
        self.ending = nn.Conv2d(width, out_channels * max(self.scale_factor, 1) * max(self.scale_factor, 1), kernel_size=3, padding=1)

        channels = width
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for num_blocks in encoder_blocks:
            self.encoders.append(nn.Sequential(*[NAFBlock(channels, dropout_rate) for _ in range(num_blocks)]))
            self.downs.append(Downsample(channels))
            channels *= 2

        self.middle = nn.Sequential(*[NAFBlock(channels, dropout_rate) for _ in range(middle_blocks)])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for num_blocks in decoder_blocks:
            self.ups.append(Upsample(channels))
            channels //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(channels, dropout_rate) for _ in range(num_blocks)]))

        if self.scale_factor > 1:
            self.output_shuffle = nn.PixelShuffle(self.scale_factor)
        else:
            self.output_shuffle = nn.Identity()
        self.base_upsampler = BaseUpsampler(out_channels=self.out_channels, scale_factor=self.scale_factor, mode=self.base_interp_mode)

    def forward(self, features: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        input_h, input_w = features.shape[-2:]
        features, pads = pad_tensor_to_multiple(features, self.pad_multiple, mode="reflect")
        x_raw, _ = pad_tensor_to_multiple(x_raw, self.pad_multiple, mode="reflect")

        x = self.intro(features)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)

        x = self.middle(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = up(x)
            x = x + skip
            x = decoder(x)

        residual = self.output_shuffle(self.ending(x))
        if self.scale_factor > 1:
            base = self.base_upsampler(x_raw)
            scaled_pads = tuple(pad * self.scale_factor for pad in pads)
            residual = crop_to_shape(residual, (input_h * self.scale_factor, input_w * self.scale_factor), pads=scaled_pads)
            base = crop_to_shape(base, (input_h * self.scale_factor, input_w * self.scale_factor), pads=scaled_pads)
            return base + residual

        residual = crop_to_shape(residual, (input_h, input_w), pads=pads)
        base = crop_to_shape(x_raw[:, : self.out_channels], (input_h, input_w), pads=pads)
        return base + residual
