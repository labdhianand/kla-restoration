from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from kla_restore.models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        return yaml.safe_load(handle)


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as handle:
        json.dump(payload, handle, indent=2)


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if not all(key.startswith("module.") for key in state_dict):
        return state_dict
    return {key[len("module.") :]: value for key, value in state_dict.items()}


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def infer_model_in_channels(model: torch.nn.Module) -> int:
    base_model = unwrap_model(model)
    for attr in ("head", "stem", "input_proj"):
        layer = getattr(base_model, attr, None)
        if hasattr(layer, "in_channels"):
            return int(layer.in_channels)
    return 1


def infer_input_feature_flags(model: torch.nn.Module) -> dict[str, Any]:
    base_model = unwrap_model(model)
    return {
        "use_degradation_map": bool(
            getattr(base_model, "expects_degradation_map", infer_model_in_channels(model) > 1)
        ),
        "append_noise_map": bool(getattr(base_model, "expects_noise_map", False)),
        "append_gat_input": bool(getattr(base_model, "expects_gat_input", False)),
        "filter_bank": list(getattr(base_model, "expects_filter_bank", [])),
    }


def extract_image_prediction(output: Any) -> torch.Tensor:
    if isinstance(output, dict):
        if "image" in output:
            return output["image"]
        if "pred" in output:
            return output["pred"]
    if torch.is_tensor(output):
        return output
    raise TypeError(f"Unsupported model output type: {type(output)!r}")


def extract_aux_prediction(output: Any, key: str) -> torch.Tensor | None:
    if isinstance(output, dict):
        value = output.get(key)
        if torch.is_tensor(value):
            return value
    return None


def load_model_from_checkpoint(checkpoint_path: str | Path, device: torch.device | str) -> tuple[torch.nn.Module, dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location=device)
    model_name = payload["model_name"]
    model_kwargs = payload.get("model_kwargs", {})
    model = build_model(model_name, **model_kwargs)
    state_dict = strip_module_prefix(payload["state_dict"])
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, payload
