#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.models import MODEL_REGISTRY, build_model


ARCHITECTURES = [
    "hat_sr",
    "srformer_sr",
    "dat_sr",
    "grl_sr",
    "fftformer_sr",
    "promptir_sr",
    "adair_sr",
    "mambair_sr",
    "mambairv2_sr",
    "atd_sr",
]


def default_kwargs(name: str) -> dict[str, int]:
    if name in {"fftformer_sr", "adair_sr", "mambair_sr", "abair_sr"}:
        return {"in_channels": 1, "embed_dim": 24, "depth": 2, "scale": 2}
    return {"in_channels": 1, "embed_dim": 24, "depth": 2, "heads": 4, "scale": 2}


def main() -> int:
    x = torch.randn(2, 1, 128, 128)
    for name in ARCHITECTURES:
        model = build_model(name, **default_kwargs(name))
        model.eval()
        with torch.no_grad():
            y = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(f"{name:14s} out={tuple(y.shape)} params={params / 1e6:.2f}M")
        assert y.shape == (2, 1, 256, 256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
