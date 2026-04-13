#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
BASICSR_ROOT = ROOT / "third_party" / "BasicSR"
if str(BASICSR_ROOT) not in sys.path:
    sys.path.insert(0, str(BASICSR_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basicsr.archs.rrdbnet_arch import RRDBNet
from kla_restore.metrics import compute_psnr, compute_ssim


def _load_gray(path: Path) -> np.ndarray:
    image = np.load(path).astype(np.float32)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image.ndim != 2:
        raise ValueError(f"Unsupported input shape for {path}: {image.shape}")
    return np.clip(image, 0.0, 1.0)


def _to_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.repeat(image[None, None, ...], 3, axis=1).astype(np.float32)).to(device)


def _from_tensor(prediction: torch.Tensor, reduce_mode: str) -> np.ndarray:
    tensor = prediction.detach().float().cpu()[0]
    if reduce_mode == "luma":
        gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
    elif reduce_mode == "first":
        gray = tensor[0]
    else:
        gray = tensor.mean(dim=0)
    return np.clip(gray.numpy().astype(np.float32), 0.0, 1.0)


def _predict(model: RRDBNet, tensor: torch.Tensor, tta: bool, reduce_mode: str) -> np.ndarray:
    variants = [(tensor, lambda x: x)]
    if tta:
        variants.extend(
            [
                (torch.flip(tensor, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
                (torch.flip(tensor, dims=[-2]), lambda x: torch.flip(x, dims=[-2])),
                (torch.flip(tensor, dims=[-2, -1]), lambda x: torch.flip(x, dims=[-2, -1])),
            ]
        )
    preds = []
    for aug_tensor, invert in variants:
        preds.append(invert(model(aug_tensor)))
    mean_pred = torch.stack(preds, dim=0).mean(dim=0)
    return _from_tensor(mean_pred, reduce_mode=reduce_mode)


def _extract_state_dict(payload: dict[str, object]) -> dict[str, torch.Tensor]:
    if "params_ema" in payload:
        return payload["params_ema"]
    if "params" in payload:
        return payload["params"]
    if all(isinstance(value, torch.Tensor) for value in payload.values()):
        return payload
    raise KeyError(f"Unable to infer state_dict keys from checkpoint keys: {sorted(payload.keys())[:10]}")


def _write_submission_csv(submission_dir: Path, output_csv: Path) -> None:
    rows = []
    for idx, path in enumerate(sorted(submission_dir.glob("*.npy")), start=1):
        arr = np.load(path).astype(np.float32)
        buffer = BytesIO()
        np.save(buffer, arr)
        rows.append({"id": idx, "npy_base64": base64.b64encode(buffer.getvalue()).decode()})
    import pandas as pd

    pd.DataFrame(rows).to_csv(output_csv, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RealESRGAN/RealESRNet x2 RRDB checkpoints on grayscale .npy inputs.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gt-dir")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--reduce-mode", choices=["mean", "luma", "first"], default="mean")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--write-submission-csv", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = _extract_state_dict(checkpoint)

    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt_dir) if args.gt_dir else None

    rows = []
    input_paths = sorted(input_dir.glob("*.npy"))
    if not input_paths:
        raise SystemExit(f"No .npy files found in {input_dir}")

    with torch.no_grad():
        for path in tqdm(input_paths, desc=Path(args.checkpoint).stem):
            image = _load_gray(path)
            tensor = _to_tensor(image, device=device)
            pred = _predict(model, tensor, tta=args.tta, reduce_mode=args.reduce_mode)
            np.save(output_dir / path.name, pred.astype(np.float32))
            if gt_dir is not None:
                gt = _load_gray(gt_dir / path.name)
                rows.append({"id": path.stem, "psnr": float(compute_psnr(pred, gt)), "ssim": float(compute_ssim(pred, gt))})

    summary = {"samples": len(input_paths), "output_dir": str(output_dir)}
    if rows:
        metrics_csv = output_dir.parent / "metrics.csv"
        with metrics_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "psnr", "ssim"])
            writer.writeheader()
            writer.writerows(rows)
        summary["metrics_csv"] = str(metrics_csv)
        summary["mean_psnr"] = float(np.mean([row["psnr"] for row in rows]))
        summary["mean_ssim"] = float(np.mean([row["ssim"] for row in rows]))

    if args.write_submission_csv:
        submission_csv = output_dir.parent / "submission.csv"
        _write_submission_csv(output_dir, submission_csv)
        summary["submission_csv"] = str(submission_csv)

    summary_path = output_dir.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
