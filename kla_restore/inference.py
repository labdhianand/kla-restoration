from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from kla_restore.data import prepare_model_inputs
from kla_restore.utils import (
    extract_image_prediction,
    infer_input_feature_flags,
    load_model_from_checkpoint,
    unwrap_model,
)


def _forward_model(model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    input_feature_flags = infer_input_feature_flags(model)
    model_inputs = prepare_model_inputs(inputs, **input_feature_flags)
    return extract_image_prediction(model(model_inputs))


def _tile_starts(length: int, tile_size: int, step: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, step))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def predict_tiled(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    tile_size: int = 0,
    tile_overlap: int = 32,
) -> torch.Tensor:
    if tile_size <= 0:
        return _forward_model(model, inputs)

    base_model = unwrap_model(model)
    scale = int(getattr(base_model, "scale", 1))
    batch_outputs = []

    for sample in inputs:
        sample = sample.unsqueeze(0)
        _, _, height, width = sample.shape
        crop_size = min(tile_size, height, width)
        if crop_size <= 0 or (crop_size >= height and crop_size >= width):
            batch_outputs.append(_forward_model(model, sample))
            continue

        step = max(crop_size - tile_overlap, 1)
        starts_y = _tile_starts(height, crop_size, step)
        starts_x = _tile_starts(width, crop_size, step)

        output = sample.new_zeros((1, 1, height * scale, width * scale))
        weight = sample.new_zeros((1, 1, height * scale, width * scale))
        for top in starts_y:
            for left in starts_x:
                tile = sample[:, :, top : top + crop_size, left : left + crop_size]
                pred_tile = _forward_model(model, tile)
                top_hr = top * scale
                left_hr = left * scale
                bottom_hr = top_hr + pred_tile.shape[-2]
                right_hr = left_hr + pred_tile.shape[-1]
                output[:, :, top_hr:bottom_hr, left_hr:right_hr] += pred_tile
                weight[:, :, top_hr:bottom_hr, left_hr:right_hr] += 1.0

        batch_outputs.append(output / weight.clamp_min(1.0))

    return torch.cat(batch_outputs, dim=0)


def predict_with_tta(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    use_tta: bool,
    tile_size: int = 0,
    tile_overlap: int = 32,
) -> torch.Tensor:
    if not use_tta:
        return predict_tiled(model, inputs, tile_size=tile_size, tile_overlap=tile_overlap)

    transforms = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[-1]),
        lambda x: torch.flip(x, dims=[-2]),
        lambda x: torch.flip(x, dims=[-1, -2]),
    ]
    preds = []
    for transform in transforms:
        pred = predict_tiled(model, transform(inputs), tile_size=tile_size, tile_overlap=tile_overlap)
        preds.append(transform(pred))
    return torch.stack(preds, dim=0).mean(dim=0)


def normalize_weights(weights: list[float] | None, n_models: int) -> list[float]:
    if weights is None:
        return [1.0 / n_models] * n_models
    if len(weights) != n_models:
        raise ValueError(f"Expected {n_models} weights, got {len(weights)}")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("Ensemble weights must sum to a positive value")
    return [float(weight) / total for weight in weights]


def load_models(
    checkpoints: list[str | Path], device: torch.device | str
) -> tuple[list[torch.nn.Module], list[dict[str, Any]]]:
    models: list[torch.nn.Module] = []
    payloads: list[dict[str, Any]] = []
    for checkpoint in checkpoints:
        model, payload = load_model_from_checkpoint(checkpoint, device=device)
        model.eval()
        models.append(model)
        payloads.append(payload)
    return models, payloads


def predict_ensemble(
    models: list[torch.nn.Module],
    weights: list[float],
    inputs: torch.Tensor,
    use_tta: bool,
    tile_size: int = 0,
    tile_overlap: int = 32,
) -> torch.Tensor:
    if len(models) != len(weights):
        raise ValueError("models and weights must have the same length")

    output: torch.Tensor | None = None
    for model, weight in zip(models, weights):
        pred = predict_with_tta(model, inputs, use_tta=use_tta, tile_size=tile_size, tile_overlap=tile_overlap)
        weighted = pred * float(weight)
        output = weighted if output is None else output + weighted
    if output is None:
        raise ValueError("No models supplied for ensemble prediction")
    return output
