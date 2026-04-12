#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import discover_samples
from features.filters import FeatureConfig, FeatureExtractor
from utils.io import load_image


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute analytic feature stacks for paired LR images.")
    parser.add_argument("--lr-dir", required=True)
    parser.add_argument("--gt-dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--use-dwt-lh", action="store_true")
    parser.add_argument("--keep-rgb", action="store_true")
    args = parser.parse_args()

    config = FeatureConfig(keep_rgb=args.keep_rgb, use_dwt_lh=args.use_dwt_lh)
    extractor = FeatureExtractor(config)
    samples = discover_samples(lr_dir=args.lr_dir, gt_dir=args.gt_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "count": len(samples),
        "feature_config": config.__dict__,
        "config_hash": extractor.config_hash(),
        "items": [],
    }
    for sample in samples:
        image = load_image(sample["lr"])
        payload = extractor.cache_payload(image)
        path = output_dir / f"{sample['id']}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **payload)
        manifest["items"].append({"id": sample["id"], "path": str(path)})

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
