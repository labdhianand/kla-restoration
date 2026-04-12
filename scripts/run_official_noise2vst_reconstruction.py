#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
N2VST_ROOT = ROOT / "third_party" / "Noise2VST" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(N2VST_ROOT) not in sys.path:
    sys.path.insert(0, str(N2VST_ROOT))

from kla_restore.metrics import compute_psnr, compute_ssim
from kla_restore.noise2vst import fit_poisson_gaussian_from_pairs
from noise2vst.models.drunet import DRUNet
from noise2vst.models.ffdnet import FFDNet
from noise2vst.models.noise2vst import Noise2VST


def _generalized_anscombe(image: np.ndarray, gain_slope: float, read_var: float) -> np.ndarray:
    x = np.clip(image.astype(np.float32), 0.0, 1.0)
    a = max(float(gain_slope), 1e-8)
    b = max(float(read_var), 0.0)
    return (2.0 / np.sqrt(a)) * np.sqrt(np.maximum(a * x + 0.375 * a * a + b, 1e-12)).astype(np.float32)


def _inverse_generalized_anscombe(transformed: np.ndarray, gain_slope: float, read_var: float) -> np.ndarray:
    a = max(float(gain_slope), 1e-8)
    b = max(float(read_var), 0.0)
    y = transformed.astype(np.float32)
    restored = (((y * np.sqrt(a) * 0.5) ** 2.0) - 0.375 * a * a - b) / a
    return np.clip(restored, 0.0, 1.0)


def _robust_normalize(image: np.ndarray, low: float, high: float) -> np.ndarray:
    denom = max(float(high) - float(low), 1e-6)
    return np.clip((image.astype(np.float32) - float(low)) / denom, 0.0, 1.0)


def _robust_denormalize(image: np.ndarray, low: float, high: float) -> np.ndarray:
    return image.astype(np.float32) * (float(high) - float(low)) + float(low)


def _load_ids(split_file: Path, section: str, max_samples: int) -> list[str]:
    with split_file.open() as handle:
        split = json.load(handle)
    ids = [str(item) for item in split[section]]
    return ids if max_samples <= 0 else ids[:max_samples]


def _load_gray_npy(path: Path) -> np.ndarray:
    image = np.load(path).astype(np.float32)
    if image.ndim == 3:
        image = image[..., 0]
    return np.clip(image, 0.0, 1.0)


def _upsample_to(image: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    h, w = target_shape
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32).clip(0.0, 1.0)


def _to_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(image).to(device=device, dtype=torch.float32).view(1, 1, *image.shape)


def _to_u8(image: np.ndarray) -> np.ndarray:
    return (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _save_preview(path: Path, lr_up: np.ndarray, pred: np.ndarray, gt: np.ndarray, psnr: float, ssim: float) -> None:
    h, w = gt.shape
    gap = 8
    title_h = 30
    canvas = Image.new("L", (3 * w + 2 * gap, h + title_h), 255)
    draw = ImageDraw.Draw(canvas)
    panels = [("bicubic input", lr_up), (f"Noise2VST {psnr:.2f}/{ssim:.3f}", pred), ("GT", gt)]
    for idx, (title, image) in enumerate(panels):
        x = idx * (w + gap)
        draw.text((x + 4, 8), title, fill=0)
        canvas.paste(Image.fromarray(_to_u8(image), mode="L"), (x, title_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _estimate_gat_stats(args: argparse.Namespace, calibration_ids: list[str]) -> dict[str, float]:
    subset = calibration_ids if args.gat_calibration_samples <= 0 else calibration_ids[: args.gat_calibration_samples]
    lr_up_images: list[np.ndarray] = []
    gt_images: list[np.ndarray] = []
    for sample_id in tqdm(subset, desc="calibrating GAT"):
        gt = _load_gray_npy(Path(args.gt_dir) / f"{sample_id}.npy")
        lr = _load_gray_npy(Path(args.lr_dir) / f"{sample_id}.npy")
        lr_up = _upsample_to(lr, gt.shape)
        lr_up_images.append(lr_up)
        gt_images.append(gt)
    gain_slope, read_var = fit_poisson_gaussian_from_pairs(lr_up_images, gt_images, bins=args.gat_noise_bins)
    gat_values = [_generalized_anscombe(image, gain_slope, read_var).reshape(-1) for image in lr_up_images]
    flat = np.concatenate(gat_values)
    return {
        "gain_slope": float(gain_slope),
        "read_var": float(read_var),
        "gat_low": float(np.percentile(flat, args.gat_low_percentile)),
        "gat_high": float(np.percentile(flat, args.gat_high_percentile)),
        "gat_low_percentile": float(args.gat_low_percentile),
        "gat_high_percentile": float(args.gat_high_percentile),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the official sherbret/Noise2VST implementation on paired reconstruction data.")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--split-section", default="val_ids")
    parser.add_argument("--output-dir", default="outputs/noise2vst_official/val16")
    parser.add_argument("--weights-dir", default="third_party/Noise2VST/pretrained_weights")
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--pre-vst", choices=["none", "gat"], default="none")
    parser.add_argument("--gat-calibration-section", default="train_ids")
    parser.add_argument("--gat-calibration-samples", type=int, default=256)
    parser.add_argument("--gat-noise-bins", type=int, default=32)
    parser.add_argument("--gat-low-percentile", type=float, default=0.5)
    parser.add_argument("--gat-high-percentile", type=float, default=99.5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)

    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "predictions"
    preview_dir = output_dir / "previews"
    model_dir = output_dir / "models"
    for directory in (pred_dir, preview_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)

    weights_dir = Path(args.weights_dir)
    ffdnet = FFDNet(color=False).to(device).eval()
    drunet = DRUNet(color=False).to(device).eval()
    ffdnet.load_state_dict(torch.load(weights_dir / "ffdnet_gray.pth", map_location=device), strict=True)
    drunet.load_state_dict(torch.load(weights_dir / "drunet_gray.pth", map_location=device), strict=True)
    for model in (ffdnet, drunet):
        model.requires_grad_(False)

    ids = _load_ids(Path(args.split_file), args.split_section, args.max_samples)
    gat_stats = None
    if args.pre_vst == "gat":
        calibration_ids = _load_ids(Path(args.split_file), args.gat_calibration_section, args.gat_calibration_samples)
        gat_stats = _estimate_gat_stats(args, calibration_ids)

    rows: list[dict[str, float | str]] = []
    progress = tqdm(ids, desc="official Noise2VST")
    for sample_id in progress:
        gt = _load_gray_npy(Path(args.gt_dir) / f"{sample_id}.npy")
        lr = _load_gray_npy(Path(args.lr_dir) / f"{sample_id}.npy")
        lr_up = _upsample_to(lr, gt.shape)
        if gat_stats is None:
            n2vst_input = lr_up
        else:
            gat = _generalized_anscombe(lr_up, gat_stats["gain_slope"], gat_stats["read_var"])
            n2vst_input = _robust_normalize(gat, gat_stats["gat_low"], gat_stats["gat_high"])
        noisy = _to_tensor(n2vst_input, device)

        patch_size = min(args.patch_size, gt.shape[0], gt.shape[1])
        if patch_size < 8:
            raise ValueError(f"Image {sample_id} is too small for Noise2VST patch training: {gt.shape}")

        n2vst = Noise2VST(nb_knots=128, inverse=True).to(device)
        n2vst.fit(
            noisy,
            ffdnet,
            nb_iterations=args.iterations,
            patch_size=patch_size,
            batch_size=args.batch_size,
            stride=args.stride,
            lr=args.lr,
        )
        with torch.no_grad():
            pred_t = n2vst(noisy, drunet).clamp(0.0, 1.0)
        pred_n2vst = pred_t.squeeze().detach().cpu().numpy().astype(np.float32)
        if gat_stats is None:
            pred = pred_n2vst
        else:
            pred_gat = _robust_denormalize(pred_n2vst, gat_stats["gat_low"], gat_stats["gat_high"])
            pred = _inverse_generalized_anscombe(pred_gat, gat_stats["gain_slope"], gat_stats["read_var"])

        psnr = compute_psnr(pred, gt)
        ssim = compute_ssim(pred, gt)
        rows.append({"id": sample_id, "psnr": psnr, "ssim": ssim})
        np.save(pred_dir / f"{sample_id}.npy", pred)
        Image.fromarray(_to_u8(pred), mode="L").save(pred_dir / f"{sample_id}.png")
        _save_preview(preview_dir / f"{sample_id}.png", lr_up, pred, gt, psnr, ssim)
        torch.save(n2vst.state_dict(), model_dir / f"{sample_id}.pt")
        progress.set_postfix(psnr=f"{psnr:.3f}", ssim=f"{ssim:.4f}")

    mean_psnr = float(np.mean([float(row["psnr"]) for row in rows])) if rows else 0.0
    mean_ssim = float(np.mean([float(row["ssim"]) for row in rows])) if rows else 0.0
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "implementation": "official sherbret/Noise2VST",
        "repo": "https://github.com/sherbret/Noise2VST",
        "commit": "02b839d",
        "pre_vst": args.pre_vst,
        "gat_stats": gat_stats,
        "samples": len(rows),
        "iterations_per_image": args.iterations,
        "mean_psnr": mean_psnr,
        "mean_ssim": mean_ssim,
        "metrics_csv": str(output_dir / "metrics.csv"),
        "predictions_dir": str(pred_dir),
        "previews_dir": str(preview_dir),
    }
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
