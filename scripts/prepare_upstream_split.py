from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def link_split(split_name: str, root: Path, force: bool) -> None:
    split_path = root / "data" / "splits" / f"{split_name}.json"
    payload = json.loads(split_path.read_text())

    source_gt = root / "data" / "raw" / "train" / "train" / "GT"
    source_lq = root / "data" / "raw" / "train" / "train" / "NoisyLR"
    target_root = root / "data" / "upstream" / split_name

    for subset in ("train", "val"):
        ids = payload[f"{subset}_ids"]
        for kind, source_dir in (("GT", source_gt), ("NoisyLR", source_lq)):
            subset_dir = target_root / subset / kind
            subset_dir.mkdir(parents=True, exist_ok=True)
            for sample_id in ids:
                file_name = f"{sample_id}.npy"
                src = source_dir / file_name
                dst = subset_dir / file_name
                if dst.exists() or dst.is_symlink():
                    if not force:
                        continue
                    dst.unlink()
                os.symlink(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="fold0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    link_split(args.split, root, args.force)


if __name__ == "__main__":
    main()
