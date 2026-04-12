from __future__ import annotations

from copy import deepcopy

import torch


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.ema = deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        ema_state = self.ema.state_dict()
        model_state = model.state_dict()
        for key, value in ema_state.items():
            if not value.dtype.is_floating_point:
                value.copy_(model_state[key])
                continue
            value.mul_(self.decay).add_(model_state[key], alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, object]:
        return {"decay": self.decay, "ema": self.ema.state_dict()}

    def load_state_dict(self, payload: dict[str, object]) -> None:
        self.decay = float(payload["decay"])
        self.ema.load_state_dict(payload["ema"])  # type: ignore[arg-type]
