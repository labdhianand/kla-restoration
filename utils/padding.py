from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def pad_tensor_to_multiple(
    tensor: torch.Tensor,
    multiple: int,
    mode: str = "reflect",
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    _, _, height, width = tensor.shape
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    if pad_h == 0 and pad_w == 0:
        return tensor, (0, 0, 0, 0)
    padded = F.pad(tensor, (left, right, top, bottom), mode=mode)
    return padded, (left, right, top, bottom)


def crop_to_shape(tensor: torch.Tensor, shape: Tuple[int, int], pads: tuple[int, int, int, int] | None = None) -> torch.Tensor:
    target_h, target_w = shape
    if pads is not None:
        left, right, top, bottom = pads
        h_slice = slice(top, tensor.shape[-2] - bottom if bottom > 0 else tensor.shape[-2])
        w_slice = slice(left, tensor.shape[-1] - right if right > 0 else tensor.shape[-1])
        tensor = tensor[..., h_slice, w_slice]
    return tensor[..., :target_h, :target_w]


def pad_tensor_to_shape(tensor: torch.Tensor, shape: Tuple[int, int], mode: str = "reflect") -> torch.Tensor:
    target_h, target_w = shape
    height, width = tensor.shape[-2:]
    pad_h = max(target_h - height, 0)
    pad_w = max(target_w - width, 0)
    if pad_h == 0 and pad_w == 0:
        return tensor
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    return F.pad(tensor, (left, right, top, bottom), mode=mode)
