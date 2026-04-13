#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
NAFNET_ROOT = ROOT / "third_party" / "NAFNet"
if str(NAFNET_ROOT) not in sys.path:
    sys.path.insert(0, str(NAFNET_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basicsr.models import create_model
from basicsr.utils.options import parse as parse_upstream_options
from kla_restore.metrics import compute_psnr, compute_ssim


def _load_npy_image(path: Path) -> np.ndarray:
    image = np.load(path).astype(np.float32)
    if image.ndim == 2:
        return np.clip(image, 0.0, 1.0)
    if image.ndim == 3 and image.shape[2] == 1:
        return np.clip(image[:, :, 0], 0.0, 1.0)
    raise ValueError(f"Unsupported input shape for {path}: {image.shape}")


def _resize_image(image: np.ndarray, scale: int, mode: str) -> np.ndarray:
    if scale == 1:
        return image.astype(np.float32)
    interpolation = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
    }[mode]
    height, width = image.shape[:2]
    return cv2.resize(image, (width * scale, height * scale), interpolation=interpolation).astype(np.float32)


def _to_tensor(image: np.ndarray, device: torch.device, repeat_gray_to_rgb: bool = False) -> torch.Tensor:
    if image.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got {image.shape}")
    if repeat_gray_to_rgb:
        return torch.from_numpy(np.repeat(image[None, None, ...], 3, axis=1).astype(np.float32)).to(device)
    return torch.from_numpy(image[None, None, ...].astype(np.float32)).to(device)


def _apply_tta(tensor: torch.Tensor) -> list[tuple[torch.Tensor, callable]]:
    return [
        (tensor, lambda x: x),
        (torch.flip(tensor, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
        (torch.flip(tensor, dims=[-2]), lambda x: torch.flip(x, dims=[-2])),
        (torch.flip(tensor, dims=[-2, -1]), lambda x: torch.flip(x, dims=[-2, -1])),
    ]


def _reduce_prediction(prediction: torch.Tensor, mode: str) -> np.ndarray:
    if prediction.ndim != 3:
        raise ValueError(f"Expected CHW prediction, got {prediction.shape}")
    if prediction.shape[0] == 1:
        return np.clip(prediction[0].numpy().astype(np.float32), 0.0, 1.0)
    if mode == "mean":
        reduced = prediction.mean(dim=0)
    elif mode == "luma":
        reduced = 0.299 * prediction[0] + 0.587 * prediction[1] + 0.114 * prediction[2]
    elif mode == "first":
        reduced = prediction[0]
    else:
        raise ValueError(f"Prediction has {prediction.shape[0]} channels but reduce mode is '{mode}'")
    return np.clip(reduced.numpy().astype(np.float32), 0.0, 1.0)


def _predict(model, tensor: torch.Tensor, tta: bool, reduce_rgb_to_gray: str) -> np.ndarray:
    augments = _apply_tta(tensor) if tta else [(tensor, lambda x: x)]
    preds: list[torch.Tensor] = []
    for aug_tensor, invert in augments:
        model.feed_data(data={"lq": aug_tensor})
        if model.opt["val"].get("grids", False):
            model.grids()
        model.test()
        if model.opt["val"].get("grids", False):
            model.grids_inverse()
        visuals = model.get_current_visuals()
        pred = invert(visuals["result"].detach().float().cpu())
        preds.append(pred)
    mean_pred = torch.stack(preds, dim=0).mean(dim=0)
    return _reduce_prediction(mean_pred[0].cpu(), reduce_rgb_to_gray)


def _write_submission_csv(submission_dir: Path, output_csv: Path) -> None:
    rows = []
    for idx, path in enumerate(sorted(submission_dir.glob("*.npy")), start=1):
        arr = np.load(path)
        buffer = BytesIO()
        np.save(buffer, arr.astype(np.float32))
        rows.append({"id": idx, "npy_base64": base64.b64encode(buffer.getvalue()).decode()})
    import pandas as pd

    pd.DataFrame(rows).to_csv(output_csv, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run upstream BasicSR/NAFNet checkpoints on grayscale .npy inputs.")
    parser.add_argument("--config", required=True, help="YAML config for the upstream model.")
    parser.add_argument("--checkpoint", help="Optional checkpoint override.")
    parser.add_argument("--input-dir", required=True, help="Directory with input .npy files.")
    parser.add_argument("--output-dir", required=True, help="Directory to save output .npy files.")
    parser.add_argument("--gt-dir", help="Optional GT directory for evaluation.")
    parser.add_argument("--pre-upscale", choices=["none", "nearest", "bilinear", "bicubic", "area"], default="none")
    parser.add_argument("--upscale-factor", type=int, default=1)
    parser.add_argument("--tta", action="store_true", help="Use 4-way flip TTA.")
    parser.add_argument("--repeat-gray-to-rgb", action="store_true", help="Repeat grayscale inputs to 3 channels.")
    parser.add_argument(
        "--reduce-rgb-to-gray",
        choices=["mean", "luma", "first"],
        default="mean",
        help="How to collapse RGB model outputs back to a single grayscale plane.",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--write-submission-csv", action="store_true")
    args = parser.parse_args()

    opt = parse_upstream_options(args.config, is_train=False)
    opt["dist"] = False
    opt["num_gpu"] = 0 if args.cpu or not torch.cuda.is_available() else 1
    if args.checkpoint:
        opt["path"]["pretrain_network_g"] = str(Path(args.checkpoint))

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model = create_model(opt)
    model.net_g.eval()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt_dir) if args.gt_dir else None

    rows: list[dict[str, float | str]] = []
    input_paths = sorted(input_dir.glob("*.npy"))
    if not input_paths:
        raise SystemExit(f"No .npy files found in {input_dir}")

    for path in tqdm(input_paths, desc=Path(args.config).stem):
        image = _load_npy_image(path)
        if args.pre_upscale != "none":
            image = _resize_image(image, scale=max(int(args.upscale_factor), 1), mode=args.pre_upscale)
        tensor = _to_tensor(image, device=device, repeat_gray_to_rgb=args.repeat_gray_to_rgb)
        pred = _predict(model, tensor, tta=args.tta, reduce_rgb_to_gray=args.reduce_rgb_to_gray)
        np.save(output_dir / path.name, pred.astype(np.float32))

        if gt_dir is not None:
            gt = _load_npy_image(gt_dir / path.name)
            if gt.shape != pred.shape:
                raise ValueError(f"Prediction/GT size mismatch for {path.name}: {pred.shape} vs {gt.shape}")
            rows.append(
                {
                    "id": path.stem,
                    "psnr": float(compute_psnr(pred, gt)),
                    "ssim": float(compute_ssim(pred, gt)),
                }
            )

    summary = {"samples": len(input_paths), "output_dir": str(output_dir)}
    if rows:
        metrics_csv = output_dir.parent / "metrics.csv"
        with metrics_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "psnr", "ssim"])
            writer.writeheader()
            writer.writerows(rows)
        summary["metrics_csv"] = str(metrics_csv)
        summary["mean_psnr"] = float(np.mean([float(row["psnr"]) for row in rows]))
        summary["mean_ssim"] = float(np.mean([float(row["ssim"]) for row in rows]))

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
