#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import RestorationTrainDataset, load_split_file
from kla_restore.inference import predict_with_tta
from kla_restore.metrics import compute_batch_metrics
from kla_restore.utils import load_model_from_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint with per-bucket validation metrics.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tile-size", type=int, default=0)
    parser.add_argument("--tile-overlap", type=int, default=32)
    parser.add_argument("--output-json", default="outputs/reports/stratified_eval.json")
    parser.add_argument("--output-csv", default="outputs/reports/stratified_eval.csv")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    split = load_split_file(args.split_file)
    dataset = RestorationTrainDataset(
        gt_dir=args.gt_dir,
        lr_dir=args.lr_dir,
        sample_ids=list(split["val_ids"]),
        patch_size_hr=0,
        scale=2,
        augment=False,
        synthetic_prob=0.0,
        lr_aug_prob=0.0,
        return_bucket=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available() and not args.cpu,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, _ = load_model_from_checkpoint(args.checkpoint, device=device)
    model.eval()

    preds = []
    targets = []
    buckets: list[str] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="stratified eval"):
            lr = batch["lr"].to(device, non_blocking=True)
            pred = predict_with_tta(
                model,
                lr,
                use_tta=args.tta,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
            ).clamp(0.0, 1.0)
            preds.append(pred.cpu().numpy()[:, 0].astype(np.float32))
            targets.append(batch["gt"].numpy()[:, 0].astype(np.float32))
            buckets.extend([str(item) for item in batch["bucket"]])

    preds_np = np.concatenate(preds, axis=0)
    targets_np = np.concatenate(targets, axis=0)
    overall = compute_batch_metrics(preds_np, targets_np)

    rows = [{"bucket": "overall", "count": len(buckets), "psnr": overall["psnr"], "ssim": overall["ssim"]}]
    for bucket in sorted(set(buckets)):
        indices = [idx for idx, value in enumerate(buckets) if value == bucket]
        bucket_metrics = compute_batch_metrics(preds_np[indices], targets_np[indices])
        rows.append(
            {
                "bucket": bucket,
                "count": len(indices),
                "psnr": bucket_metrics["psnr"],
                "ssim": bucket_metrics["ssim"],
            }
        )

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({"checkpoint": args.checkpoint, "rows": rows}, indent=2))

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["bucket", "count", "psnr", "ssim"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    for row in rows:
        print(f"{row['bucket']}: count={row['count']} psnr={row['psnr']:.4f} ssim={row['ssim']:.4f}")
    print(f"wrote {output_json}")
    print(f"wrote {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
