#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.training import train_from_config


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


def model_kwargs(name: str, embed_dim: int, depth: int) -> dict[str, int]:
    if name in {"fftformer_sr", "adair_sr", "mambair_sr", "abair_sr"}:
        return {"in_channels": 1, "embed_dim": embed_dim, "depth": depth, "scale": 2}
    return {"in_channels": 1, "embed_dim": embed_dim, "depth": depth, "heads": 4, "scale": 2}


def build_config(args: argparse.Namespace, name: str) -> dict:
    return {
        "experiment_name": f"{name}_zoo",
        "seed": args.seed,
        "output_dir": str(Path(args.output_root) / f"{name}_zoo"),
        "data": {
            "gt_dir": "data/raw/train/train/GT",
            "lr_dir": "data/raw/train/train/NoisyLR",
            "split_file": args.split_file,
            "val_fraction": 0.1,
            "scale": 2,
            "patch_size_hr": args.patch_size_hr,
            "batch_size": args.batch_size,
            "val_batch_size": args.val_batch_size,
            "num_workers": args.num_workers,
            "synthetic_prob": args.synthetic_prob,
            "lr_aug_prob": args.lr_aug_prob,
        },
        "model": {
            "name": name,
            "kwargs": model_kwargs(name, args.embed_dim, args.depth),
        },
        "loss": {
            "charbonnier": args.charbonnier,
            "ssim": args.ssim,
            "gradient": args.gradient,
        },
        "training": {
            "epochs": args.epochs,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "amp": True,
            "data_parallel": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the recent image-restoration architecture zoo sequentially.")
    parser.add_argument("--architectures", nargs="+", default=ARCHITECTURES)
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--output-root", default="outputs/checkpoints/arch_zoo")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--embed-dim", type=int, default=40)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--val-batch-size", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--patch-size-hr", type=int, default=256)
    parser.add_argument("--synthetic-prob", type=float, default=0.45)
    parser.add_argument("--lr-aug-prob", type=float, default=0.55)
    parser.add_argument("--charbonnier", type=float, default=1.0)
    parser.add_argument("--ssim", type=float, default=0.25)
    parser.add_argument("--gradient", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    invalid = sorted(set(args.architectures) - set(ARCHITECTURES))
    if invalid:
        raise ValueError(f"Unknown architecture(s): {invalid}")

    for name in args.architectures:
        print(f"\n=== Training {name} ===")
        train_from_config(build_config(args, name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
