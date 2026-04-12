from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad_to_window(x: torch.Tensor, window_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    _, _, h, w = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, (pad_h, pad_w)


def _unpad(x: torch.Tensor, pad_hw: tuple[int, int]) -> torch.Tensor:
    pad_h, pad_w = pad_hw
    if pad_h:
        x = x[:, :, :-pad_h, :]
    if pad_w:
        x = x[:, :, :, :-pad_w]
    return x


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class ChannelGate(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class ConvFFN(nn.Module):
    def __init__(self, channels: int, expansion: float = 2.0) -> None:
        super().__init__()
        hidden = int(channels * expansion)
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden * 2, 1),
            nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2),
            nn.GELU(),
            nn.Conv2d(hidden * 2, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedDConvFFN(nn.Module):
    def __init__(self, channels: int, expansion: float = 2.0) -> None:
        super().__init__()
        hidden = int(channels * expansion)
        self.project_in = nn.Conv2d(channels, hidden * 2, 1)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2)
        self.project_out = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(a) * b)


class WindowAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4, window_size: int = 8) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")
        self.channels = channels
        self.heads = heads
        self.window_size = window_size
        self.scale = (channels // heads) ** -0.5
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_pad, pad_hw = _pad_to_window(x, self.window_size)
        _, _, hp, wp = x_pad.shape
        ws = self.window_size

        windows = x_pad.view(b, c, hp // ws, ws, wp // ws, ws)
        windows = windows.permute(0, 2, 4, 3, 5, 1).reshape(-1, ws * ws, c)

        qkv = self.qkv(windows).reshape(windows.shape[0], ws * ws, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(windows.shape[0], ws * ws, c)
        out = self.proj(out)

        out = out.view(b, hp // ws, wp // ws, ws, ws, c)
        out = out.permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)
        return _unpad(out, pad_hw)


class ShiftedWindowAttention(WindowAttention):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shift = self.window_size // 2
        shifted = torch.roll(x, shifts=(-shift, -shift), dims=(-2, -1))
        out = super().forward(shifted)
        return torch.roll(out, shifts=(shift, shift), dims=(-2, -1))


class ChannelSelfAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.dwconv = nn.Conv2d(channels * 3, channels * 3, 3, padding=1, groups=channels * 3)
        self.project_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.dwconv(self.qkv(x)).chunk(3, dim=1)
        q = q.reshape(b, self.heads, c // self.heads, h * w)
        k = k.reshape(b, self.heads, c // self.heads, h * w)
        v = v.reshape(b, self.heads, c // self.heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.project_out(out)


class PixelShuffleSRHead(nn.Module):
    def __init__(self, channels: int, out_channels: int = 1, scale: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, out_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BaseRestorer(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, scale: int) -> None:
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(in_channels, embed_dim, 3, padding=1)
        self.tail = PixelShuffleSRHead(embed_dim, in_channels, scale=scale)

    def residual_output(self, lr: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(lr, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return base + self.tail(feat)


class HATBlock(nn.Module):
    def __init__(self, channels: int, heads: int, window_size: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.window_attn = WindowAttention(channels, heads=heads, window_size=window_size)
        self.channel_attn = ChannelSelfAttention(channels, heads=heads)
        self.overlap = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.mix = nn.Conv2d(channels * 3, channels, 1)
        self.norm2 = LayerNorm2d(channels)
        self.ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.mix(torch.cat([self.window_attn(y), self.channel_attn(y), self.overlap(y)], dim=1))
        x = x + y
        return x + self.ffn(self.norm2(x))


class HATSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, heads: int = 4, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[HATBlock(embed_dim, heads=heads, window_size=8) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.body(self.head(x))
        return self.residual_output(x, feat)


class PSABlock(nn.Module):
    def __init__(self, channels: int, heads: int, window_size: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.reduce = nn.Conv2d(channels, channels, 1, groups=4)
        self.attn_large = WindowAttention(channels, heads=heads, window_size=window_size)
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.norm2 = LayerNorm2d(channels)
        self.ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.reduce(self.norm1(x))
        y = y + torch.roll(y, shifts=(1, -1), dims=(-2, -1))
        x = x + self.attn_large(y) + self.local(y)
        return x + self.ffn(self.norm2(x))


class SRFormerSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, heads: int = 4, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[PSABlock(embed_dim, heads=heads, window_size=16) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class DATBlock(nn.Module):
    def __init__(self, channels: int, heads: int, window_size: int, spatial: bool) -> None:
        super().__init__()
        self.spatial = spatial
        self.norm1 = LayerNorm2d(channels)
        self.spatial_attn = WindowAttention(channels, heads=heads, window_size=window_size)
        self.channel_attn = ChannelSelfAttention(channels, heads=heads)
        self.aim = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.Sigmoid())
        self.norm2 = LayerNorm2d(channels)
        self.spatial_gate_ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        primary = self.spatial_attn(y) if self.spatial else self.channel_attn(y)
        secondary = self.channel_attn(y) if self.spatial else self.spatial_attn(y)
        gate = self.aim(primary)
        x = x + primary + gate * secondary
        return x + self.spatial_gate_ffn(self.norm2(x))


class DATSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, heads: int = 4, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(
            *[DATBlock(embed_dim, heads=heads, window_size=8, spatial=(idx % 2 == 0)) for idx in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class GRLBlock(nn.Module):
    def __init__(self, channels: int, heads: int, window_size: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.window = WindowAttention(channels, heads=heads, window_size=window_size)
        self.h_stripe = nn.Conv2d(channels, channels, kernel_size=(1, 15), padding=(0, 7), groups=channels)
        self.v_stripe = nn.Conv2d(channels, channels, kernel_size=(15, 1), padding=(7, 0), groups=channels)
        self.channel = ChannelGate(channels)
        self.mix = nn.Conv2d(channels * 4, channels, 1)
        self.norm2 = LayerNorm2d(channels)
        self.ffn = ConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        global_regional_local = torch.cat(
            [self.window(y), self.h_stripe(y), self.v_stripe(y), self.channel(y)],
            dim=1,
        )
        x = x + self.mix(global_regional_local)
        return x + self.ffn(self.norm2(x))


class GRLSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, heads: int = 4, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[GRLBlock(embed_dim, heads=heads, window_size=8) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class FFTBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.spatial_q = nn.Conv2d(channels, channels, 1)
        self.spatial_k = nn.Conv2d(channels, channels, 1)
        self.freq_gate = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.Sigmoid())
        self.norm2 = LayerNorm2d(channels)
        self.dffn_gate = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        # FFT kernels are fragile in fp16; keep this branch in fp32 and bound the
        # frequency response so the first training epochs do not explode.
        if hasattr(torch.amp, "autocast"):
            amp_context = torch.amp.autocast(device_type=y.device.type, enabled=False)
        elif y.device.type == "cuda":
            amp_context = torch.cuda.amp.autocast(enabled=False)
        else:
            amp_context = nullcontext()
        with amp_context:
            y32 = y.float()
            q = torch.fft.rfft2(self.spatial_q(y32), norm="ortho")
            k = torch.fft.rfft2(self.spatial_k(y32), norm="ortho")
            freq_mask = torch.sigmoid(k.real).to(q.dtype)
            freq = torch.fft.irfft2(q * freq_mask, s=y.shape[-2:], norm="ortho")
        freq = freq.to(dtype=y.dtype)
        x = x + self.freq_gate(y) * freq
        y = self.norm2(x)
        return x + self.ffn(y) * torch.sigmoid(self.dffn_gate(y))


class FFTFormerSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[FFTBlock(embed_dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class PromptBlock(nn.Module):
    def __init__(self, channels: int, prompt_len: int = 8) -> None:
        super().__init__()
        self.prompts = nn.Parameter(torch.randn(prompt_len, channels, 1, 1) * 0.02)
        self.selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, prompt_len, 1),
            nn.Softmax(dim=1),
        )
        self.fuse = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.selector(x)
        prompt = torch.sum(weights.unsqueeze(2) * self.prompts.view(1, -1, x.shape[1], 1, 1), dim=1)
        prompt = prompt.expand_as(x)
        return self.fuse(torch.cat([x, prompt], dim=1))


class PromptIRBlock(nn.Module):
    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.prompt = PromptBlock(channels)
        self.norm1 = LayerNorm2d(channels)
        self.attn = ChannelSelfAttention(channels, heads=heads)
        self.norm2 = LayerNorm2d(channels)
        self.ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.prompt(x)
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class PromptIRSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, heads: int = 4, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[PromptIRBlock(embed_dim, heads=heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class AdaIRBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.low_proj = nn.Conv2d(channels, channels, 1)
        self.high_proj = nn.Conv2d(channels, channels, 1)
        self.mod = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, 1),
            nn.Sigmoid(),
        )
        self.ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        low = F.avg_pool2d(y, kernel_size=3, stride=1, padding=1)
        high = y - low
        low = self.low_proj(low)
        high = self.high_proj(high)
        gate = self.mod(torch.cat([low, high], dim=1))
        x = x + gate * low + (1.0 - gate) * high
        return x + self.ffn(self.norm(x))


class AdaIRSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[AdaIRBlock(embed_dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class ScanMix(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.in_proj = nn.Conv2d(channels, channels * 2, 1)
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.out_proj = nn.Conv2d(channels, channels, 1)
        self.channel = ChannelGate(channels)

    def _scan(self, x: torch.Tensor, dim: int, reverse: bool = False) -> torch.Tensor:
        if reverse:
            x = torch.flip(x, dims=[dim])
        out = torch.cumsum(x, dim=dim)
        denom = torch.arange(1, x.shape[dim] + 1, device=x.device, dtype=x.dtype)
        shape = [1] * x.ndim
        shape[dim] = -1
        out = out / denom.view(*shape)
        if reverse:
            out = torch.flip(out, dims=[dim])
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        content, gate = self.in_proj(x).chunk(2, dim=1)
        gate = torch.sigmoid(gate)
        local = self.local(content)
        scans = (
            self._scan(content, dim=-1)
            + self._scan(content, dim=-1, reverse=True)
            + self._scan(content, dim=-2)
            + self._scan(content, dim=-2, reverse=True)
        ) * 0.25
        return self.out_proj(self.channel(local + gate * scans))


class MambaIRBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.scan = ScanMix(channels)
        self.norm2 = LayerNorm2d(channels)
        self.ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.scan(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class MambaIRSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[MambaIRBlock(embed_dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class AttentiveSSMBlock(nn.Module):
    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.scan = ScanMix(channels)
        self.attn = ChannelSelfAttention(channels, heads=heads)
        self.mix = nn.Conv2d(channels * 2, channels, 1)
        self.ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        x = x + self.mix(torch.cat([self.scan(y), self.attn(y)], dim=1))
        return x + self.ffn(self.norm(x))


class MambaIRv2SR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, heads: int = 4, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[AttentiveSSMBlock(embed_dim, heads=heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class TokenDictionaryAttention(nn.Module):
    def __init__(self, channels: int, heads: int, dictionary_size: int = 32) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")
        self.heads = heads
        self.dictionary_size = dictionary_size
        self.head_dim = channels // heads
        self.scale = self.head_dim**-0.5
        self.dictionary = nn.Parameter(torch.randn(dictionary_size, channels) * 0.02)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.q(x).flatten(2).transpose(1, 2)
        q = q.reshape(b, h * w, self.heads, self.head_dim).transpose(1, 2)

        dictionary = self.dictionary.unsqueeze(0).expand(b, self.dictionary_size, c)
        k = self.k(dictionary).reshape(b, self.dictionary_size, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(dictionary).reshape(b, self.dictionary_size, self.heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(b, h * w, c).transpose(1, 2).reshape(b, c, h, w)
        return self.proj(out)


class ATDBlock(nn.Module):
    def __init__(self, channels: int, heads: int, window_size: int, dictionary_size: int = 32) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.dictionary_attn = TokenDictionaryAttention(channels, heads=heads, dictionary_size=dictionary_size)
        self.window_attn = WindowAttention(channels, heads=heads, window_size=window_size)
        self.category_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.mix = nn.Conv2d(channels * 2, channels, 1)
        self.norm2 = LayerNorm2d(channels)
        self.ffn = GatedDConvFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        dictionary_context = self.dictionary_attn(y)
        local_context = self.window_attn(y)
        gate = self.category_gate(dictionary_context)
        x = x + self.mix(torch.cat([dictionary_context, gate * local_context], dim=1))
        return x + self.ffn(self.norm2(x))


class ATDSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, heads: int = 4, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(
            *[ATDBlock(embed_dim, heads=heads, window_size=8, dictionary_size=32) for _ in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))


class LowRankAdapter(nn.Module):
    def __init__(self, channels: int, rank: int = 8) -> None:
        super().__init__()
        self.down = nn.Conv2d(channels, rank, 1)
        self.up = nn.Conv2d(rank, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.gelu(self.down(x)))


class ABAIRBlock(nn.Module):
    def __init__(self, channels: int, adapters: int = 4) -> None:
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.backbone = GatedDConvFFN(channels)
        self.adapters = nn.ModuleList([LowRankAdapter(channels) for _ in range(adapters)])
        self.estimator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, adapters, 1),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        weights = self.estimator(y)
        adapter_out = 0.0
        for idx, adapter in enumerate(self.adapters):
            adapter_out = adapter_out + weights[:, idx : idx + 1] * adapter(y)
        return x + self.backbone(y) + adapter_out


class ABAIRSR(BaseRestorer):
    def __init__(self, in_channels: int = 1, embed_dim: int = 48, depth: int = 6, scale: int = 2) -> None:
        super().__init__(in_channels, embed_dim, scale)
        self.body = nn.Sequential(*[ABAIRBlock(embed_dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_output(x, self.body(self.head(x)))
