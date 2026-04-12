#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import RestorationTestDataset
from kla_restore.inference import predict_with_tta
from kla_restore.utils import load_model_from_checkpoint


def _write_submission_csv(submission_dir: Path, output_csv: Path) -> None:
    rows = []
    files = sorted(submission_dir.glob("*.npy"))
    for idx, file in enumerate(files, start=1):
        arr = np.load(file)
        buffer = BytesIO()
        np.save(buffer, arr)
        rows.append({"id": idx, "npy_base64": base64.b64encode(buffer.getvalue()).decode()})
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local inference and build a Kaggle submission file.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-dir", default="data/raw/Test_NoisyLR/NoisyLR")
    parser.add_argument("--output-dir", default="outputs/submissions/latest/submission")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tile-size", type=int, default=0)
    parser.add_argument("--tile-overlap", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(args.checkpoint, device=device)

    dataset = RestorationTestDataset(args.input_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="inference"):
            lr = batch["lr"].to(device, non_blocking=True)
            pred = predict_with_tta(
                model,
                lr,
                use_tta=args.tta,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
            ).clamp(0.0, 1.0)
            pred_np = pred.cpu().numpy()[:, 0].astype(np.float32)
            for sample_id, arr in zip(batch["id"], pred_np):
                np.save(output_dir / f"{sample_id}.npy", arr)

    output_csv = output_dir.parent / "submission.csv"
    _write_submission_csv(output_dir, output_csv)
    print(f"wrote {len(dataset)} arrays to {output_dir}")
    print(f"submission csv: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
