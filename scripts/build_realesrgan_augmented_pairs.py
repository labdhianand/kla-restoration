#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import augment_existing_lr, load_split_file, synthesize_lr_from_gt


def _safe_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def _write_pair(gt_out: Path, lq_out: Path, gt_src: Path, lq: np.ndarray) -> None:
    _safe_symlink(gt_src, gt_out)
    np.save(lq_out, np.clip(lq.astype(np.float32), 0.0, 1.0))


def _populate_validation(val_ids: list[str], gt_dir: Path, lr_dir: Path, output_root: Path) -> None:
    val_gt = output_root / "val" / "GT"
    val_lq = output_root / "val" / "NoisyLR"
    if val_gt.parent.exists():
        shutil.rmtree(val_gt.parent)
    val_gt.mkdir(parents=True, exist_ok=True)
    val_lq.mkdir(parents=True, exist_ok=True)
    for sample_id in tqdm(val_ids, desc="val_links"):
        _safe_symlink(gt_dir / f"{sample_id}.npy", val_gt / f"{sample_id}.npy")
        _safe_symlink(lr_dir / f"{sample_id}.npy", val_lq / f"{sample_id}.npy")


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an augmented paired dataset for Real-ESRGAN fine-tuning.")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--output-root", default="data/realesrgan/fold0_aug")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--synthetic-per-sample", type=int, default=2)
    parser.add_argument("--lr-aug-per-sample", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--val-count", type=int, default=0, help="If > 0, sample this many validation ids from gt-dir.")
    parser.add_argument("--with-val-links", action="store_true")
    args = parser.parse_args()
    gt_dir = Path(args.gt_dir)
    lr_dir = Path(args.lr_dir)
    output_root = Path(args.output_root)

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    split_path = Path(args.split_file)
    if split_path.exists():
        split = load_split_file(split_path)
        train_ids = list(split["train_ids"])
        val_ids = list(split["val_ids"])
    else:
        all_ids = sorted(path.stem for path in gt_dir.glob("*.npy"))
        if not all_ids:
            raise SystemExit(f"No .npy files found in {gt_dir}")
        if args.val_count < 0 or args.val_count >= len(all_ids):
            raise SystemExit(f"--val-count must be in [0, {len(all_ids) - 1}]")
        perm = rng.permutation(len(all_ids))
        val_idx = set(int(idx) for idx in perm[: args.val_count])
        train_ids = [sample_id for idx, sample_id in enumerate(all_ids) if idx not in val_idx]
        val_ids = [sample_id for idx, sample_id in enumerate(all_ids) if idx in val_idx]

    train_gt = output_root / "train" / "GT"
    train_lq = output_root / "train" / "NoisyLR"
    if train_gt.parent.exists():
        shutil.rmtree(train_gt.parent)
    train_gt.mkdir(parents=True, exist_ok=True)
    train_lq.mkdir(parents=True, exist_ok=True)

    counts = {"real": 0, "synthetic": 0, "lr_aug": 0}
    for sample_id in tqdm(train_ids, desc="train_pairs"):
        gt_src = gt_dir / f"{sample_id}.npy"
        lr_src = lr_dir / f"{sample_id}.npy"

        _safe_symlink(gt_src, train_gt / f"{sample_id}.npy")
        _safe_symlink(lr_src, train_lq / f"{sample_id}.npy")
        counts["real"] += 1

        gt = np.load(gt_src).astype(np.float32)
        lr_real = np.load(lr_src).astype(np.float32)

        for idx in range(args.synthetic_per_sample):
            np.random.seed(int(rng.integers(0, 2**31 - 1)))
            synth_lr = synthesize_lr_from_gt(gt, scale=args.scale)
            stem = f"{sample_id}_s{idx:02d}"
            _write_pair(train_gt / f"{stem}.npy", train_lq / f"{stem}.npy", gt_src, synth_lr)
            counts["synthetic"] += 1

        for idx in range(args.lr_aug_per_sample):
            np.random.seed(int(rng.integers(0, 2**31 - 1)))
            aug_lr = augment_existing_lr(lr_real)
            stem = f"{sample_id}_a{idx:02d}"
            _write_pair(train_gt / f"{stem}.npy", train_lq / f"{stem}.npy", gt_src, aug_lr)
            counts["lr_aug"] += 1

    if args.with_val_links:
        _populate_validation(val_ids, gt_dir=gt_dir, lr_dir=lr_dir, output_root=output_root)

    summary = {
        "split_file": str(split_path.resolve()) if split_path.exists() else None,
        "output_root": str(output_root.resolve()),
        "train_ids": len(train_ids),
        "val_ids": len(val_ids),
        "synthetic_per_sample": args.synthetic_per_sample,
        "lr_aug_per_sample": args.lr_aug_per_sample,
        "counts": counts,
        "total_train_pairs": int(sum(counts.values())),
    }
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
