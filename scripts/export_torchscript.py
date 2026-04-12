#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import prepare_model_inputs
from kla_restore.utils import extract_image_prediction, infer_input_feature_flags, load_model_from_checkpoint


class ExportWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.input_feature_flags = infer_input_feature_flags(model)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        model_input = prepare_model_inputs(lr, **self.input_feature_flags)
        return extract_image_prediction(self.model(model_input))


def main() -> int:
    parser = argparse.ArgumentParser(description="Export any trained checkpoint to a Kaggle-friendly TorchScript model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/kaggle_model/model.pt")
    args = parser.parse_args()

    device = torch.device("cpu")
    model, payload = load_model_from_checkpoint(args.checkpoint, device=device)
    wrapped = ExportWrapper(model)
    wrapped.eval()
    example = torch.randn(1, 1, 128, 128)
    traced = torch.jit.trace(wrapped, example, strict=False)
    traced = torch.jit.freeze(traced)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output))
    print(f"exported {payload['model_name']} to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
