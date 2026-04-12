#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.noise2vst import (
    CPWLNoise2VST,
    blind_spot_denoise,
    clip01,
    fit_poisson_gaussian_from_pairs,
    generalized_anscombe_np,
    normalize_np,
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def _resolve_ids(split_file: Path, section: str, max_samples: int) -> list[str]:
    values = _load_json(split_file).get(section)
    if not isinstance(values, list):
        raise ValueError(f"Missing split section {section} in {split_file}")
    ids = [str(item) for item in values]
    return ids[:max_samples] if max_samples > 0 else ids


def _upsample(lr: np.ndarray, scale: int) -> np.ndarray:
    h, w = lr.shape
    return cv2.resize(lr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC).astype(np.float32)


def _reflect_pad_to(image: np.ndarray, size: int) -> np.ndarray:
    pad_h = max(0, size - image.shape[0])
    pad_w = max(0, size - image.shape[1])
    if pad_h == 0 and pad_w == 0:
        return image
    return np.pad(image, ((0, pad_h), (0, pad_w)), mode="reflect")


def _random_patch(image: np.ndarray, patch_size: int) -> np.ndarray:
    image = _reflect_pad_to(image, patch_size)
    h, w = image.shape
    top = random.randint(0, h - patch_size)
    left = random.randint(0, w - patch_size)
    patch = image[top : top + patch_size, left : left + patch_size]
    if random.random() < 0.5:
        patch = patch[:, ::-1]
    if random.random() < 0.5:
        patch = patch[::-1, :]
    k = random.randint(0, 3)
    if k:
        patch = np.rot90(patch, k)
    return np.ascontiguousarray(patch.astype(np.float32))


def _estimate_global_stats(args: argparse.Namespace, sample_ids: list[str]) -> dict[str, float]:
    subset = sample_ids[: args.calibration_samples] if args.calibration_samples > 0 else sample_ids
    lr_up_images: list[np.ndarray] = []
    gt_images: list[np.ndarray] = []
    gat_values: list[np.ndarray] = []
    for sample_id in tqdm(subset, desc="calibrating PG/GAT"):
        lr = clip01(np.load(Path(args.lr_dir) / f"{sample_id}.npy").astype(np.float32))
        gt = clip01(np.load(Path(args.gt_dir) / f"{sample_id}.npy").astype(np.float32))
        lr_up = clip01(_upsample(lr, args.scale))
        lr_up_images.append(lr_up)
        gt_images.append(gt)
    gain_slope, read_var = fit_poisson_gaussian_from_pairs(lr_up_images, gt_images, bins=args.noise_bins)
    for lr_up in lr_up_images:
        gat_values.append(generalized_anscombe_np(lr_up, gain_slope, read_var).reshape(-1))
    gat_flat = np.concatenate(gat_values)
    gat_low = float(np.percentile(gat_flat, 0.5))
    gat_high = float(np.percentile(gat_flat, 99.5))
    return {
        "gain_slope": float(gain_slope),
        "read_var": float(read_var),
        "gat_low": gat_low,
        "gat_high": gat_high,
    }


def _sample_batch(args: argparse.Namespace, sample_ids: list[str], stats: dict[str, float]) -> torch.Tensor:
    patches = []
    lr_dir = Path(args.lr_dir)
    for _ in range(args.batch_size):
        sample_id = random.choice(sample_ids)
        lr = clip01(np.load(lr_dir / f"{sample_id}.npy").astype(np.float32))
        lr_up = clip01(_upsample(lr, args.scale))
        gat = generalized_anscombe_np(lr_up, stats["gain_slope"], stats["read_var"])
        gat_norm = normalize_np(gat, stats["gat_low"], stats["gat_high"])
        patches.append(_random_patch(gat_norm, args.patch_size))
    batch = np.stack(patches, axis=0)[:, None]
    return torch.from_numpy(batch)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Noise2VST CPWL transform with the paper's blind-spot objective.")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--split-section", default="train_ids")
    parser.add_argument("--output", default="outputs/noise2vst/noise2vst_global.pt")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--n-knots", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--denoiser-sigma", type=float, default=1.0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--calibration-samples", type=int, default=256)
    parser.add_argument("--noise-bins", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    sample_ids = _resolve_ids(Path(args.split_file), args.split_section, args.max_samples)
    stats = _estimate_global_stats(args, sample_ids)
    model = CPWLNoise2VST(n_knots=args.n_knots, z_min=0.0, z_max=1.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    milestones = {max(1, args.iterations // 3), max(1, (2 * args.iterations) // 3)}

    history: list[dict[str, float]] = []
    progress = tqdm(range(1, args.iterations + 1), desc="train Noise2VST")
    for step in progress:
        if step in milestones:
            for group in optimizer.param_groups:
                group["lr"] *= 0.1
        z = _sample_batch(args, sample_ids, stats).to(device)
        transformed = model.forward_vst(z)
        denoised = blind_spot_denoise(transformed, sigma=args.denoiser_sigma)
        restored = model.inverse_vst(denoised)
        loss = F.mse_loss(restored, z)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 25 == 0 or step == 1:
            row = {"step": float(step), "loss": float(loss.detach().cpu()), "lr": float(optimizer.param_groups[0]["lr"])}
            history.append(row)
            progress.set_postfix(loss=f"{row['loss']:.6f}", lr=f"{row['lr']:.2e}")

    payload = {
        "state_dict": model.state_dict(),
        "n_knots": args.n_knots,
        "z_min": 0.0,
        "z_max": 1.0,
        "gain_slope": stats["gain_slope"],
        "read_var": stats["read_var"],
        "gat_low": stats["gat_low"],
        "gat_high": stats["gat_high"],
        "denoiser_sigma": args.denoiser_sigma,
        "args": vars(args),
        "history": history,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    with output_path.with_suffix(".json").open("w") as handle:
        json.dump({k: v for k, v in payload.items() if k not in {"state_dict"}}, handle, indent=2)
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
