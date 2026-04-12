#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.metrics import compute_psnr, compute_ssim
from utils.io import load_image, save_image


def _load_ids(split_file: Path | None, split_section: str | None, pred_dir: Path, max_samples: int) -> list[str]:
    if split_file is not None and split_section is not None:
        with split_file.open() as handle:
            payload = json.load(handle)
        ids = [str(item) for item in payload[split_section]]
    else:
        ids = sorted(path.stem for path in pred_dir.iterdir() if path.is_file() and path.suffix.lower() in {".png", ".npy"})
    return ids if max_samples <= 0 else ids[:max_samples]


def _gaussian_psf(sigma: float) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel /= np.maximum(kernel.sum(), 1e-8)
    return kernel.astype(np.float32)


def _richardson_lucy(image: np.ndarray, sigma: float, iterations: int) -> np.ndarray:
    psf = _gaussian_psf(sigma)
    mirror = cv2.flip(psf, -1)
    estimate = np.clip(image.astype(np.float32), 1e-4, 1.0)
    observed = np.clip(image.astype(np.float32), 1e-4, 1.0)
    for _ in range(iterations):
        conv = cv2.filter2D(estimate, -1, psf, borderType=cv2.BORDER_REFLECT)
        relative = observed / np.clip(conv, 1e-4, None)
        estimate *= cv2.filter2D(relative, -1, mirror, borderType=cv2.BORDER_REFLECT)
        estimate = np.clip(estimate, 0.0, 1.0)
    return estimate


def _unsharp_mask(image: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    blur = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    return np.clip(image + amount * (image - blur), 0.0, 1.0)


def _wiener_like(image: np.ndarray, sigma: float, k: float) -> np.ndarray:
    psf = _gaussian_psf(sigma)
    h, w = image.shape
    psf_padded = np.zeros((h, w), dtype=np.float32)
    kh, kw = psf.shape
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -kh // 2, axis=0)
    psf_padded = np.roll(psf_padded, -kw // 2, axis=1)
    img_fft = np.fft.fft2(image.astype(np.float32))
    psf_fft = np.fft.fft2(psf_padded)
    denom = (np.abs(psf_fft) ** 2) + float(k)
    restored = np.fft.ifft2(np.conj(psf_fft) * img_fft / np.maximum(denom, 1e-8)).real
    return np.clip(restored.astype(np.float32), 0.0, 1.0)


def _apply_method(image: np.ndarray, method: str, params: dict[str, float | int]) -> np.ndarray:
    if method == "identity":
        return image.astype(np.float32)
    if method == "unsharp":
        return _unsharp_mask(image, sigma=float(params["sigma"]), amount=float(params["amount"]))
    if method == "rl":
        return _richardson_lucy(image, sigma=float(params["sigma"]), iterations=int(params["iterations"]))
    if method == "wiener":
        return _wiener_like(image, sigma=float(params["sigma"]), k=float(params["k"]))
    raise KeyError(f"Unknown method: {method}")


def _candidate_grid() -> list[tuple[str, dict[str, float | int]]]:
    candidates: list[tuple[str, dict[str, float | int]]] = [("identity", {})]
    for sigma, amount in itertools.product([0.6, 0.9, 1.2], [0.2, 0.4, 0.6]):
        candidates.append(("unsharp", {"sigma": sigma, "amount": amount}))
    for sigma, iterations in itertools.product([0.6, 0.9, 1.2], [5, 10, 20]):
        candidates.append(("rl", {"sigma": sigma, "iterations": iterations}))
    for sigma, k in itertools.product([0.6, 0.9, 1.2], [0.001, 0.003, 0.01]):
        candidates.append(("wiener", {"sigma": sigma, "k": k}))
    return candidates


def _save_preview(path: Path, inp: np.ndarray, pred: np.ndarray, gt: np.ndarray, title: str) -> None:
    h, w = gt.shape
    gap = 8
    title_h = 30
    canvas = Image.new("L", (3 * w + 2 * gap, h + title_h), 255)
    draw = ImageDraw.Draw(canvas)
    for idx, (panel_title, image) in enumerate([("input", inp), (title, pred), ("GT", gt)]):
        x = idx * (w + gap)
        draw.text((x + 4, 8), panel_title, fill=0)
        panel = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        canvas.paste(Image.fromarray(panel, mode="L"), (x, title_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep simple deblurring post-processors on existing prediction folders.")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split-file", default="")
    parser.add_argument("--split-section", default="val_ids")
    parser.add_argument("--max-samples", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    output_dir = Path(args.output_dir)
    split_file = Path(args.split_file) if args.split_file else None
    ids = _load_ids(split_file, args.split_section if split_file else None, pred_dir, args.max_samples)

    pred_images = {sample_id: load_image(pred_dir / f"{sample_id}.npy") if (pred_dir / f"{sample_id}.npy").exists() else load_image(pred_dir / f"{sample_id}.png") for sample_id in ids}
    gt_images = {sample_id: load_image(gt_dir / f"{sample_id}.npy") if (gt_dir / f"{sample_id}.npy").exists() else load_image(gt_dir / f"{sample_id}.png") for sample_id in ids}
    pred_images = {key: value[..., 0] if value.ndim == 3 else value for key, value in pred_images.items()}
    gt_images = {key: value[..., 0] if value.ndim == 3 else value for key, value in gt_images.items()}

    search_rows: list[dict[str, object]] = []
    best_score = float("-inf")
    best_candidate: tuple[str, dict[str, float | int]] = ("identity", {})
    for method, params in tqdm(_candidate_grid(), desc="deblur sweep"):
        psnrs = []
        ssims = []
        for sample_id in ids:
            processed = _apply_method(pred_images[sample_id], method, params)
            psnrs.append(compute_psnr(processed, gt_images[sample_id]))
            ssims.append(compute_ssim(processed, gt_images[sample_id]))
        mean_psnr = float(np.mean(psnrs))
        mean_ssim = float(np.mean(ssims))
        row = {"method": method, "params": json.dumps(params, sort_keys=True), "mean_psnr": mean_psnr, "mean_ssim": mean_ssim}
        search_rows.append(row)
        if mean_psnr > best_score:
            best_score = mean_psnr
            best_candidate = (method, params)

    best_method, best_params = best_candidate
    pred_out = output_dir / "predictions"
    preview_out = output_dir / "previews"
    pred_out.mkdir(parents=True, exist_ok=True)
    preview_out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for sample_id in ids:
        processed = _apply_method(pred_images[sample_id], best_method, best_params)
        psnr = compute_psnr(processed, gt_images[sample_id])
        ssim = compute_ssim(processed, gt_images[sample_id])
        rows.append({"id": sample_id, "psnr": psnr, "ssim": ssim})
        save_image(pred_out / f"{sample_id}.png", processed)
        np.save(pred_out / f"{sample_id}.npy", processed.astype(np.float32))
        _save_preview(preview_out / f"{sample_id}.png", pred_images[sample_id], processed, gt_images[sample_id], f"{best_method} {psnr:.2f}/{ssim:.3f}")

    with (output_dir / "sweep.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "params", "mean_psnr", "mean_ssim"])
        writer.writeheader()
        writer.writerows(search_rows)
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "input_dir": str(pred_dir),
        "samples": len(ids),
        "best_method": best_method,
        "best_params": best_params,
        "mean_psnr": float(np.mean([float(row["psnr"]) for row in rows])) if rows else 0.0,
        "mean_ssim": float(np.mean([float(row["ssim"]) for row in rows])) if rows else 0.0,
        "metrics_csv": str(output_dir / "metrics.csv"),
        "sweep_csv": str(output_dir / "sweep.csv"),
        "predictions_dir": str(pred_out),
        "previews_dir": str(preview_out),
    }
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
