#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
import json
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
from kla_restore.inference import load_models, normalize_weights, predict_ensemble


def _write_submission_csv(submission_dir: Path, output_csv: Path) -> None:
    rows = []
    for idx, file in enumerate(sorted(submission_dir.glob("*.npy")), start=1):
        arr = np.load(file)
        buffer = BytesIO()
        np.save(buffer, arr)
        rows.append({"id": idx, "npy_base64": base64.b64encode(buffer.getvalue()).decode()})
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def _load_spec(path: str | None) -> tuple[list[str], list[float] | None]:
    if path is None:
        return [], None
    with Path(path).open() as handle:
        payload = json.load(handle)
    checkpoints = [str(item) for item in payload["checkpoints"]]
    weights = [float(item) for item in payload["weights"]]
    return checkpoints, weights


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ensemble inference and build a Kaggle submission file.")
    parser.add_argument("--spec", help="JSON produced by scripts/search_ensemble.py")
    parser.add_argument("--checkpoint", action="append", default=[], help="Checkpoint path. Can be repeated.")
    parser.add_argument("--weights", nargs="*", type=float)
    parser.add_argument("--input-dir", default="data/raw/Test_NoisyLR/NoisyLR")
    parser.add_argument("--output-dir", default="outputs/submissions/ensemble/submission")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tile-size", type=int, default=0)
    parser.add_argument("--tile-overlap", type=int, default=32)
    args = parser.parse_args()

    spec_checkpoints, spec_weights = _load_spec(args.spec)
    checkpoints = spec_checkpoints + list(args.checkpoint)
    if not checkpoints:
        raise SystemExit("No checkpoints supplied")
    weights = normalize_weights(args.weights if args.weights is not None else spec_weights, len(checkpoints))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, _ = load_models(checkpoints, device=device)

    dataset = RestorationTestDataset(args.input_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch in tqdm(loader, desc="ensemble inference"):
            lr = batch["lr"].to(device, non_blocking=True)
            pred = predict_ensemble(
                models,
                weights,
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
    print(f"checkpoints: {len(checkpoints)}")
    print("weights:", ", ".join(f"{weight:.6f}" for weight in weights))
    print(f"wrote {len(dataset)} arrays to {output_dir}")
    print(f"submission csv: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
