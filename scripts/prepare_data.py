#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import create_split_file, extract_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract the competition archive and create a validation split.")
    parser.add_argument("--zip-path", default="kla-ai-hack-x-iit-h-2026.zip")
    parser.add_argument("--extract-dir", default="data/raw")
    parser.add_argument("--split-path", default="data/splits/fold0.json")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    extract_dir = Path(args.extract_dir)
    gt_dir = extract_dir / "train" / "train" / "GT"
    lr_dir = extract_dir / "train" / "train" / "NoisyLR"

    if not args.skip_extract and not gt_dir.exists():
        extract_dataset(args.zip_path, extract_dir)

    split = create_split_file(
        gt_dir=gt_dir,
        lr_dir=lr_dir,
        output_path=args.split_path,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(f"split saved to {args.split_path}")
    print(f"train={len(split['train_ids'])} val={len(split['val_ids'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
