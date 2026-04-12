from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from kla_restore.data import filter_bank_num_channels, resolve_filter_bank_specs


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1) -> None:
        super().__init__()
        padding = dilation
        groups = 8 if out_channels >= 8 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ExpertResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.body = ConvBlock(channels, channels, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class SobelHint(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) / 4.0
        sobel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) / 4.0
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        grad_x = F.conv2d(image, self.sobel_x, padding=1)
        grad_y = F.conv2d(image, self.sobel_y, padding=1)
        magnitude = torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)
        flat = magnitude.flatten(start_dim=2)
        scale = flat.mean(dim=-1, keepdim=True) + 2.0 * flat.std(dim=-1, keepdim=True, unbiased=False) + 1e-6
        return torch.clamp((flat / scale).view_as(magnitude), 0.0, 1.0)


def _softplus_inverse(value: float) -> float:
    return math.log(math.exp(value) - 1.0)


class MonotoneSplineVST(nn.Module):
    def __init__(self, bins: int = 16) -> None:
        super().__init__()
        if bins < 2:
            raise ValueError("bins must be >= 2")
        self.bins = bins
        initial = torch.full((bins,), _softplus_inverse(1.0), dtype=torch.float32)
        self.log_slopes = nn.Parameter(initial)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image[:, :1].clamp(0.0, 1.0)
        bin_width = 1.0 / self.bins
        slopes = F.softplus(self.log_slopes).view(1, self.bins, 1, 1, 1) + 1e-4
        left = torch.linspace(0.0, 1.0 - bin_width, self.bins, device=x.device, dtype=x.dtype).view(
            1, self.bins, 1, 1, 1
        )
        x_expanded = x.unsqueeze(1)
        span = torch.clamp(x_expanded - left, min=0.0, max=bin_width)
        return (slopes * span).sum(dim=1)


class DualExpertSR(nn.Module):
    def __init__(
        self,
        in_channels: int | None = 2,
        base_channels: int = 48,
        num_blocks: int = 6,
        scale: int = 2,
        use_degradation_map: bool | None = None,
        use_noise_map_input: bool = False,
        use_gat_input: bool = False,
        filter_bank: list[str] | tuple[str, ...] | None = None,
        use_vst_stem: bool = False,
        vst_bins: int = 16,
    ) -> None:
        super().__init__()
        self.scale = scale
        if use_degradation_map is None:
            use_degradation_map = bool(in_channels is not None and in_channels > 1)
        self.filter_bank = resolve_filter_bank_specs(filter_bank)
        filter_bank_channels = filter_bank_num_channels(self.filter_bank)
        computed_in_channels = 1 + int(use_degradation_map) + int(use_noise_map_input) + int(use_gat_input) + filter_bank_channels
        if in_channels is None:
            in_channels = computed_in_channels
        if int(in_channels) != computed_in_channels:
            raise ValueError(
                f"in_channels={in_channels} does not match configured feature count {computed_in_channels}"
            )
        self.use_degradation_map = bool(use_degradation_map)
        self.use_noise_map_input = bool(use_noise_map_input)
        self.use_gat_input = bool(use_gat_input)
        self.use_vst_stem = bool(use_vst_stem)
        self.expects_degradation_map = self.use_degradation_map
        self.expects_noise_map = self.use_noise_map_input
        self.expects_gat_input = self.use_gat_input
        self.expects_filter_bank = list(self.filter_bank)

        self.edge_hint = SobelHint()
        self.vst_stem = MonotoneSplineVST(bins=vst_bins) if self.use_vst_stem else None

        head_in_channels = in_channels + 1 + int(self.use_vst_stem)
        structure_aux_channels = 1 + int(self.use_vst_stem)
        texture_aux_channels = 1 + int(self.use_noise_map_input or self.use_vst_stem)
        gate_aux_channels = 2 + int(self.use_noise_map_input or self.use_vst_stem)

        self.head = nn.Conv2d(head_in_channels, base_channels, kernel_size=3, padding=1)
        self.shared = ConvBlock(base_channels, base_channels)

        self.structure_in = nn.Conv2d(base_channels + structure_aux_channels, base_channels, kernel_size=1)
        self.texture_in = nn.Conv2d(base_channels + texture_aux_channels, base_channels, kernel_size=1)
        self.structure_branch = nn.Sequential(
            *[ExpertResidualBlock(base_channels, dilation=2 if idx % 2 == 0 else 1) for idx in range(num_blocks)]
        )
        self.texture_branch = nn.Sequential(
            *[ExpertResidualBlock(base_channels, dilation=1) for _ in range(num_blocks)]
        )

        self.gate = nn.Sequential(
            nn.Conv2d(base_channels + gate_aux_channels, base_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fuse = ConvBlock(base_channels * 2, base_channels)
        self.to_hr = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * scale * scale, kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.GELU(),
        )
        self.image_head = nn.Conv2d(base_channels, 1, kernel_size=3, padding=1)
        self.edge_head = nn.Conv2d(base_channels, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        lr = x[:, :1]
        offset = 1
        degradation = x[:, offset : offset + 1] if self.use_degradation_map else torch.zeros_like(lr)
        offset += int(self.use_degradation_map)
        noise_hint = x[:, offset : offset + 1] if self.use_noise_map_input else degradation
        offset += int(self.use_noise_map_input)
        gat_hint = x[:, offset : offset + 1] if self.use_gat_input else None

        learned_vst = self.vst_stem(lr) if self.vst_stem is not None else None
        stabilized_hint = gat_hint if gat_hint is not None else (learned_vst if learned_vst is not None else lr)
        edge_hint = self.edge_hint(lr)
        base = F.interpolate(lr, scale_factor=self.scale, mode="bilinear", align_corners=False)

        head_inputs = [x, edge_hint]
        if learned_vst is not None:
            head_inputs.append(learned_vst)
        feat = self.shared(self.head(torch.cat(head_inputs, dim=1)))

        structure_inputs = [feat, edge_hint]
        if learned_vst is not None:
            structure_inputs.append(stabilized_hint)
        structure = self.structure_branch(self.structure_in(torch.cat(structure_inputs, dim=1)))

        texture_inputs = [feat, degradation]
        if self.use_noise_map_input or learned_vst is not None:
            texture_inputs.append(noise_hint)
        texture = self.texture_branch(self.texture_in(torch.cat(texture_inputs, dim=1)))

        gate_inputs = [feat, edge_hint, degradation]
        if self.use_noise_map_input or learned_vst is not None:
            gate_inputs.append(noise_hint)
        gate = self.gate(torch.cat(gate_inputs, dim=1))

        fused = gate * structure + (1.0 - gate) * texture
        fused = self.fuse(torch.cat([feat, fused], dim=1))
        hr_feat = self.to_hr(fused)

        image = base + self.image_head(hr_feat)
        edge = self.edge_head(hr_feat)
        gate_hr = F.interpolate(gate, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return {"image": image, "edge": edge, "gate": gate_hr}
