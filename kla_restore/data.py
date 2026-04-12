from __future__ import annotations

import json
import math
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pywt
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, gaussian_laplace, laplace, sobel, uniform_filter
from scipy.signal import wiener as scipy_wiener
from skimage.transform import resize
from torch.utils.data import Dataset

FILTER_BANK_GROUPS: dict[str, list[str]] = {
    "gat": ["gat"],
    "median": ["median_3"],
    "scharr": ["scharr_x", "scharr_y", "scharr_mag"],
    "log_dog": ["log_sigma_0p8", "log_sigma_1p6", "dog_0p8_1p6", "dog_1p2_2p4"],
    "gabor": [
        "gabor_s1_o0",
        "gabor_s1_o45",
        "gabor_s1_o90",
        "gabor_s1_o135",
        "gabor_s2_o0",
        "gabor_s2_o45",
        "gabor_s2_o90",
        "gabor_s2_o135",
    ],
    "wavelet_haar": ["dwt_haar_lh", "dwt_haar_hl", "dwt_haar_hh"],
    "wavelet_db2": ["dwt_db2_lh", "dwt_db2_hl", "dwt_db2_hh"],
    "local_stats_5": ["local_mean_5", "local_var_5", "local_std_5"],
    "local_stats_7": ["local_mean_7", "local_var_7", "local_std_7"],
    "guided": ["guided_5", "guided_residual_5"],
    "wiener": ["wiener_5"],
}
FILTER_BANK_GROUPS["requested_ablation"] = [
    "gat",
    "median_3",
    "scharr_x",
    "scharr_y",
    "scharr_mag",
    "log_sigma_0p8",
    "log_sigma_1p6",
    "dog_0p8_1p6",
    "dog_1p2_2p4",
    *FILTER_BANK_GROUPS["gabor"],
    *FILTER_BANK_GROUPS["wavelet_haar"],
    "local_mean_5",
    "local_var_5",
    "local_std_5",
    "guided_5",
    "guided_residual_5",
    "wiener_5",
]

def extract_dataset(zip_path: str | Path, target_dir: str | Path) -> None:
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target)


def list_sample_ids(gt_dir: str | Path, lr_dir: str | Path) -> list[str]:
    gt_ids = {path.stem for path in Path(gt_dir).glob("*.npy")}
    lr_ids = {path.stem for path in Path(lr_dir).glob("*.npy")}
    return sorted(gt_ids & lr_ids)


def _quantile_bins(values: np.ndarray, bins: int) -> np.ndarray:
    edges = np.quantile(values, np.linspace(0.0, 1.0, bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    return np.digitize(values, edges[1:-1], right=False)


def _frequency_score(image: np.ndarray) -> float:
    smooth = gaussian_filter(image, sigma=1.0)
    return float(np.mean(np.abs(image - smooth)))


def _safe_normalize_map(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    lo = float(np.quantile(image, 0.05))
    hi = float(np.quantile(image, 0.95))
    if hi - lo < 1e-6:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _safe_normalize_signed_map(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    scale = float(np.mean(np.abs(image)) + 2.0 * np.std(image) + 1e-6)
    return np.clip(image / scale, -1.0, 1.0).astype(np.float32)


def resolve_filter_bank_specs(filter_bank: list[str] | tuple[str, ...] | None) -> list[str]:
    if not filter_bank:
        return []
    resolved: list[str] = []
    for item in filter_bank:
        key = str(item)
        if key in FILTER_BANK_GROUPS:
            resolved.extend(FILTER_BANK_GROUPS[key])
        else:
            resolved.append(key)
    return resolved


def filter_bank_num_channels(filter_bank: list[str] | tuple[str, ...] | None) -> int:
    return len(resolve_filter_bank_specs(filter_bank))


def _is_signed_filter(spec: str) -> bool:
    prefixes = (
        "scharr_x",
        "scharr_y",
        "log_",
        "dog_",
        "gabor_",
        "dwt_",
        "guided_residual",
    )
    return spec.startswith(prefixes)


@lru_cache(maxsize=32)
def _gabor_kernel_np(scale_tag: str, orientation_deg: int) -> np.ndarray:
    if scale_tag == "s1":
        sigma = 1.6
        lambd = 3.2
    elif scale_tag == "s2":
        sigma = 2.8
        lambd = 6.0
    else:
        raise ValueError(f"Unknown Gabor scale tag: {scale_tag}")
    ksize = max(7, int(round(sigma * 6)) | 1)
    kernel = cv2.getGaborKernel(
        (ksize, ksize),
        sigma=sigma,
        theta=math.radians(float(orientation_deg)),
        lambd=lambd,
        gamma=0.65,
        psi=0.0,
        ktype=cv2.CV_32F,
    ).astype(np.float32)
    kernel -= float(kernel.mean())
    kernel = kernel / max(float(np.abs(kernel).sum()), 1e-6)
    return kernel


def _guided_filter_np(image: np.ndarray, radius: int = 2, eps: float = 1e-3) -> np.ndarray:
    size = 2 * radius + 1
    mean_i = uniform_filter(image, size=size, mode="nearest")
    mean_p = mean_i
    corr_i = uniform_filter(image * image, size=size, mode="nearest")
    corr_ip = corr_i
    var_i = np.clip(corr_i - mean_i * mean_i, 0.0, None)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = uniform_filter(a, size=size, mode="nearest")
    mean_b = uniform_filter(b, size=size, mode="nearest")
    return (mean_a * image + mean_b).astype(np.float32)


def _gradient_maps_np(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grad_x = sobel(image, axis=1, mode="nearest").astype(np.float32) / 8.0
    grad_y = sobel(image, axis=0, mode="nearest").astype(np.float32) / 8.0
    grad_mag = np.hypot(grad_x, grad_y).astype(np.float32)
    return grad_x, grad_y, grad_mag


def estimate_poisson_gaussian_params_np(
    image: np.ndarray,
    window_size: int = 7,
    flat_quantile: float = 0.35,
) -> tuple[float, float]:
    image = image.astype(np.float32)
    local_mean = uniform_filter(image, size=window_size, mode="nearest")
    local_sq_mean = uniform_filter(image * image, size=window_size, mode="nearest")
    local_var = np.clip(local_sq_mean - local_mean * local_mean, 0.0, None).astype(np.float32)
    _, _, grad_mag = _gradient_maps_np(image)
    mask = grad_mag <= np.quantile(grad_mag, flat_quantile)
    x = local_mean[mask].reshape(-1)
    y = local_var[mask].reshape(-1)
    if x.size < 16:
        return 0.025, 0.03

    A = np.stack([x, np.ones_like(x)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    gain = float(np.clip(coeffs[0], 1e-4, 0.25))
    read_var = float(np.clip(coeffs[1], 1e-6, 0.02))
    return gain, math.sqrt(read_var)


def generalized_anscombe_transform_np(
    image: np.ndarray,
    gain: float,
    read_std: float,
    bias: float = 0.0,
) -> np.ndarray:
    image = image.astype(np.float32)
    gain = float(max(gain, 1e-6))
    read_var = float(max(read_std * read_std, 1e-8))
    argument = np.clip(gain * (image - bias) + 0.375 * gain * gain + read_var, 1e-8, None)
    return ((2.0 / gain) * np.sqrt(argument)).astype(np.float32)


def compute_filter_bank_np(
    image: np.ndarray,
    filter_bank: list[str] | tuple[str, ...] | None,
    gain: float | None = None,
    read_std: float | None = None,
) -> list[tuple[str, np.ndarray]]:
    image = np.clip(image.astype(np.float32), 0.0, 1.0)
    specs = resolve_filter_bank_specs(filter_bank)
    if not specs:
        return []
    if gain is None or read_std is None:
        gain, read_std = estimate_poisson_gaussian_params_np(image)

    responses: list[tuple[str, np.ndarray]] = []
    for spec in specs:
        if spec == "gat":
            feature = generalized_anscombe_transform_np(image, gain=gain, read_std=read_std)
            feature = _safe_normalize_map(feature)
        elif spec == "median_3":
            feature = cv2.medianBlur((image * 255.0).round().astype(np.uint8), 3).astype(np.float32) / 255.0
        elif spec == "scharr_x":
            feature = cv2.Scharr(image, cv2.CV_32F, 1, 0)
            feature = _safe_normalize_signed_map(feature)
        elif spec == "scharr_y":
            feature = cv2.Scharr(image, cv2.CV_32F, 0, 1)
            feature = _safe_normalize_signed_map(feature)
        elif spec == "scharr_mag":
            scharr_x = cv2.Scharr(image, cv2.CV_32F, 1, 0)
            scharr_y = cv2.Scharr(image, cv2.CV_32F, 0, 1)
            feature = _safe_normalize_map(np.hypot(scharr_x, scharr_y))
        elif spec == "log_sigma_0p8":
            feature = _safe_normalize_signed_map(gaussian_laplace(image, sigma=0.8).astype(np.float32))
        elif spec == "log_sigma_1p6":
            feature = _safe_normalize_signed_map(gaussian_laplace(image, sigma=1.6).astype(np.float32))
        elif spec == "dog_0p8_1p6":
            feature = _safe_normalize_signed_map(
                gaussian_filter(image, sigma=0.8).astype(np.float32) - gaussian_filter(image, sigma=1.6).astype(np.float32)
            )
        elif spec == "dog_1p2_2p4":
            feature = _safe_normalize_signed_map(
                gaussian_filter(image, sigma=1.2).astype(np.float32) - gaussian_filter(image, sigma=2.4).astype(np.float32)
            )
        elif spec.startswith("gabor_"):
            _, scale_tag, orient_tag = spec.split("_")
            orientation = int(orient_tag[1:])
            kernel = _gabor_kernel_np(scale_tag, orientation)
            feature = _safe_normalize_signed_map(cv2.filter2D(image, cv2.CV_32F, kernel))
        elif spec.startswith("dwt_"):
            _, wavelet_name, band = spec.split("_")
            coeffs = pywt.dwt2(image, wavelet_name)
            _, (c_h, c_v, c_d) = coeffs
            band_map = {"lh": c_h, "hl": c_v, "hh": c_d}[band].astype(np.float32)
            feature = resize(
                band_map,
                image.shape,
                order=1,
                anti_aliasing=False,
                preserve_range=True,
            ).astype(np.float32)
            feature = _safe_normalize_signed_map(feature)
        elif spec.startswith("local_mean_"):
            window = int(spec.rsplit("_", 1)[-1])
            feature = uniform_filter(image, size=window, mode="nearest").astype(np.float32)
        elif spec.startswith("local_var_"):
            window = int(spec.rsplit("_", 1)[-1])
            mean = uniform_filter(image, size=window, mode="nearest")
            sq_mean = uniform_filter(image * image, size=window, mode="nearest")
            feature = _safe_normalize_map(np.clip(sq_mean - mean * mean, 0.0, None))
        elif spec.startswith("local_std_"):
            window = int(spec.rsplit("_", 1)[-1])
            mean = uniform_filter(image, size=window, mode="nearest")
            sq_mean = uniform_filter(image * image, size=window, mode="nearest")
            feature = _safe_normalize_map(np.sqrt(np.clip(sq_mean - mean * mean, 0.0, None)))
        elif spec == "guided_5":
            feature = np.clip(_guided_filter_np(image, radius=2, eps=1e-3), 0.0, 1.0).astype(np.float32)
        elif spec == "guided_residual_5":
            guided = _guided_filter_np(image, radius=2, eps=1e-3)
            feature = _safe_normalize_signed_map(image - guided)
        elif spec == "wiener_5":
            feature = np.clip(scipy_wiener(image, (5, 5)).astype(np.float32), 0.0, 1.0)
        else:
            raise KeyError(f"Unknown filter-bank spec: {spec}")
        responses.append((spec, feature.astype(np.float32)))
    return responses


def estimate_noise_std_map_np(
    image: np.ndarray,
    gain: float | None = None,
    read_std: float | None = None,
) -> np.ndarray:
    if gain is None or read_std is None:
        gain, read_std = estimate_poisson_gaussian_params_np(image)
    return np.sqrt(np.clip(gain * image + read_std * read_std, 1e-8, None)).astype(np.float32)


def estimate_degradation_map_np(
    image: np.ndarray,
    gain: float | None = None,
    read_std: float | None = None,
) -> np.ndarray:
    image = image.astype(np.float32)
    local_mean = uniform_filter(image, size=5, mode="nearest")
    local_sq_mean = uniform_filter(image * image, size=5, mode="nearest")
    local_var = np.clip(local_sq_mean - local_mean * local_mean, 0.0, None).astype(np.float32)
    blur_residual = np.abs(image - gaussian_filter(image, sigma=1.0)).astype(np.float32)
    _, _, grad_mag = _gradient_maps_np(image)
    noise_std = estimate_noise_std_map_np(image, gain=gain, read_std=read_std)

    var_norm = _safe_normalize_map(local_var)
    blur_norm = _safe_normalize_map(blur_residual)
    grad_norm = _safe_normalize_map(grad_mag)
    noise_norm = _safe_normalize_map(noise_std)
    return np.clip(0.30 * var_norm + 0.25 * blur_norm + 0.20 * grad_norm + 0.25 * noise_norm, 0.0, 1.0).astype(
        np.float32
    )


def classify_image_bucket(image: np.ndarray) -> str:
    image = np.clip(image.astype(np.float32), 0.0, 1.0)
    local_mean = uniform_filter(image, size=5, mode="nearest")
    local_sq_mean = uniform_filter(image * image, size=5, mode="nearest")
    local_var = np.clip(local_sq_mean - local_mean * local_mean, 0.0, None)
    grad_x, grad_y, grad_mag = _gradient_maps_np(image)
    lap_energy = np.abs(laplace(image, mode="nearest")).astype(np.float32)

    grad_strength = float(np.mean(grad_mag))
    lap_strength = float(np.mean(lap_energy))
    var_strength = float(np.mean(local_var))

    angles = np.mod(np.arctan2(grad_y, grad_x), math.pi)
    weights = grad_mag + 1e-6
    hist, _ = np.histogram(angles, bins=8, range=(0.0, math.pi), weights=weights)
    hist = hist.astype(np.float32)
    hist = hist / max(float(hist.sum()), 1e-6)
    orientation_complexity = float(-(hist * np.log(hist + 1e-8)).sum() / math.log(len(hist)))
    edge_density = float((grad_mag > np.quantile(grad_mag, 0.85)).mean())

    if float(image.mean()) < 0.18 and grad_strength < 0.03 and lap_strength < 0.025:
        return "dark_easy"
    if grad_strength > 0.055 and lap_strength > 0.05 and edge_density > 0.16:
        return "fine_line_texture"
    if var_strength > 0.01 and orientation_complexity > 0.72 and grad_strength < 0.09:
        return "stochastic_granular"
    return "mixed_normal"


def create_split_file(
    gt_dir: str | Path,
    lr_dir: str | Path,
    output_path: str | Path,
    val_fraction: float = 0.1,
    seed: int = 42,
    bins: int = 4,
) -> dict[str, object]:
    gt_dir = Path(gt_dir)
    lr_dir = Path(lr_dir)
    sample_ids = list_sample_ids(gt_dir, lr_dir)
    if not sample_ids:
        raise ValueError("No paired samples found for split generation")

    stats = []
    for sample_id in sample_ids:
        lr = np.load(lr_dir / f"{sample_id}.npy").astype(np.float32)
        stats.append((sample_id, float(lr.mean()), float(lr.std()), _frequency_score(lr)))

    means = np.array([item[1] for item in stats], dtype=np.float32)
    stds = np.array([item[2] for item in stats], dtype=np.float32)
    freqs = np.array([item[3] for item in stats], dtype=np.float32)

    mean_bins = _quantile_bins(means, bins)
    std_bins = _quantile_bins(stds, bins)
    freq_bins = _quantile_bins(freqs, bins)

    grouped: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    for idx, (sample_id, _, _, _) in enumerate(stats):
        key = (int(mean_bins[idx]), int(std_bins[idx]), int(freq_bins[idx]))
        grouped[key].append(sample_id)

    rng = np.random.default_rng(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    for key in sorted(grouped):
        items = list(grouped[key])
        rng.shuffle(items)
        if len(items) == 1:
            train_ids.extend(items)
            continue
        n_val = max(1, int(round(len(items) * val_fraction)))
        n_val = min(n_val, len(items) - 1)
        val_ids.extend(items[:n_val])
        train_ids.extend(items[n_val:])

    payload = {
        "seed": seed,
        "val_fraction": val_fraction,
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def load_split_file(split_path: str | Path) -> dict[str, object]:
    with Path(split_path).open() as handle:
        return json.load(handle)


def _patch_hardness_score(image: np.ndarray) -> float:
    local_mean = uniform_filter(image, size=5, mode="nearest")
    local_sq_mean = uniform_filter(image * image, size=5, mode="nearest")
    local_var = np.clip(local_sq_mean - local_mean * local_mean, 0.0, None)
    grad_x, grad_y, grad_mag = _gradient_maps_np(image)
    lap_energy = np.abs(laplace(image, mode="nearest")).astype(np.float32)

    angles = np.mod(np.arctan2(grad_y, grad_x), math.pi)
    weights = grad_mag + 1e-6
    hist, _ = np.histogram(angles, bins=8, range=(0.0, math.pi), weights=weights)
    hist = hist.astype(np.float32)
    hist = hist / max(float(hist.sum()), 1e-6)
    orientation_complexity = float(-(hist * np.log(hist + 1e-8)).sum() / math.log(len(hist)))

    return float(
        0.35 * np.mean(local_var)
        + 0.30 * np.mean(grad_mag)
        + 0.25 * np.mean(lap_energy)
        + 0.10 * orientation_complexity
    )


def _random_crop_pair(
    gt: np.ndarray,
    lr: np.ndarray,
    patch_size_hr: int,
    scale: int,
    hard_patch_mining: bool = False,
    hard_patch_candidates: int = 8,
    hard_patch_score_power: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    if patch_size_hr <= 0 or patch_size_hr >= gt.shape[0]:
        return gt, lr
    patch_size_lr = patch_size_hr // scale
    max_top = lr.shape[0] - patch_size_lr
    max_left = lr.shape[1] - patch_size_lr

    if hard_patch_mining:
        candidates = []
        scores = []
        for _ in range(max(1, hard_patch_candidates)):
            top_lr = int(np.random.randint(0, max_top + 1))
            left_lr = int(np.random.randint(0, max_left + 1))
            lr_patch = lr[top_lr : top_lr + patch_size_lr, left_lr : left_lr + patch_size_lr]
            score = max(_patch_hardness_score(lr_patch), 1e-6) ** hard_patch_score_power
            candidates.append((top_lr, left_lr))
            scores.append(score)
        probs = np.asarray(scores, dtype=np.float64)
        probs = probs / probs.sum()
        top_lr, left_lr = candidates[int(np.random.choice(len(candidates), p=probs))]
    else:
        top_lr = int(np.random.randint(0, max_top + 1))
        left_lr = int(np.random.randint(0, max_left + 1))

    top_hr = top_lr * scale
    left_hr = left_lr * scale
    return (
        gt[top_hr : top_hr + patch_size_hr, left_hr : left_hr + patch_size_hr],
        lr[top_lr : top_lr + patch_size_lr, left_lr : left_lr + patch_size_lr],
    )


def _random_pair_geometry(gt: np.ndarray, lr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.random.rand() < 0.5:
        gt = np.flip(gt, axis=0)
        lr = np.flip(lr, axis=0)
    if np.random.rand() < 0.5:
        gt = np.flip(gt, axis=1)
        lr = np.flip(lr, axis=1)
    k = int(np.random.randint(0, 4))
    if k:
        gt = np.rot90(gt, k)
        lr = np.rot90(lr, k)
    return np.ascontiguousarray(gt), np.ascontiguousarray(lr)


def _resize_image(image: np.ndarray, output_shape: tuple[int, int], order: int) -> np.ndarray:
    return resize(
        image,
        output_shape,
        order=order,
        anti_aliasing=order > 0,
        preserve_range=True,
    ).astype(np.float32)


def synthesize_lr_from_gt(gt: np.ndarray, scale: int = 2) -> np.ndarray:
    image = gt.astype(np.float32)

    # Empirical analysis of the paired train set shows the native LR is closest to
    # bicubic 2x downsampling with little additional blur.
    if np.random.rand() < 0.35:
        sigma = float(np.random.uniform(0.0, 0.45))
        image = gaussian_filter(image, sigma=sigma)

    gamma = float(np.random.uniform(0.92, 1.08))
    image = np.clip(image, 0.0, 1.0) ** gamma

    target_shape = (image.shape[0] // scale, image.shape[1] // scale)
    interp_order = int(np.random.choice([3, 3, 3, 1, 0]))
    image = _resize_image(image, target_shape, order=interp_order)

    if np.random.rand() < 0.15:
        sigma = float(np.random.uniform(0.0, 0.25))
        image = gaussian_filter(image, sigma=sigma)

    # Calibrated Poisson-Gaussian degradation:
    # var(y | x) ~= gain * x + read_std^2
    gain = float(np.random.uniform(0.018, 0.034))
    read_std = float(np.random.uniform(0.010, 0.045))
    positive = np.clip(image, 0.0, None)
    image = np.random.poisson(positive / gain).astype(np.float32) * gain
    image = image + np.random.normal(0.0, read_std, size=image.shape).astype(np.float32)

    if np.random.rand() < 0.35:
        image = image + image * np.random.normal(0.0, float(np.random.uniform(0.0, 0.025)), size=image.shape).astype(
            np.float32
        )

    image = image * float(np.random.uniform(0.985, 1.025)) + float(np.random.uniform(-0.01, 0.02))
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def augment_existing_lr(lr: np.ndarray) -> np.ndarray:
    image = lr.astype(np.float32)
    if np.random.rand() < 0.2:
        sigma = float(np.random.uniform(0.0, 0.25))
        image = gaussian_filter(image, sigma=sigma)
    if np.random.rand() < 0.65:
        gain = float(np.random.uniform(0.015, 0.03))
        read_std = float(np.random.uniform(0.0, 0.03))
        image = np.random.poisson(np.clip(image, 0.0, None) / gain).astype(np.float32) * gain
        image = image + np.random.normal(0.0, read_std, size=image.shape).astype(np.float32)
    if np.random.rand() < 0.25:
        image = image + image * np.random.normal(0.0, float(np.random.uniform(0.0, 0.02)), size=image.shape).astype(
            np.float32
        )
    if np.random.rand() < 0.35:
        image = image * float(np.random.uniform(0.99, 1.02)) + float(np.random.uniform(-0.01, 0.015))
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def _normalize_feature_torch(feature: torch.Tensor) -> torch.Tensor:
    flat = feature.flatten(start_dim=2)
    scale = flat.mean(dim=-1, keepdim=True) + 2.0 * flat.std(dim=-1, keepdim=True, unbiased=False) + 1e-6
    return torch.clamp((flat / scale).view_as(feature), 0.0, 1.0)


def _normalize_signed_feature_torch(feature: torch.Tensor) -> torch.Tensor:
    flat = feature.flatten(start_dim=2)
    scale = flat.abs().mean(dim=-1, keepdim=True) + 2.0 * flat.std(dim=-1, keepdim=True, unbiased=False) + 1e-6
    return torch.clamp((flat / scale).view_as(feature), -1.0, 1.0)


def _make_depthwise_kernel(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    channels = image.shape[1]
    return kernel.to(device=image.device, dtype=image.dtype).repeat(channels, 1, 1, 1)


def _conv2d_same(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    pad_h = kernel.shape[-2] // 2
    pad_w = kernel.shape[-1] // 2
    padded = F.pad(image, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    return F.conv2d(padded, _make_depthwise_kernel(image, kernel), groups=image.shape[1])


def _gaussian_blur_torch(image: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    coords = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel_1d = torch.exp(-(coords.square()) / (2.0 * float(sigma) * float(sigma)))
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-6)
    kernel_h = kernel_1d.view(1, 1, -1, 1)
    kernel_w = kernel_1d.view(1, 1, 1, -1)
    blurred = _conv2d_same(image, kernel_h)
    return _conv2d_same(blurred, kernel_w)


def _median_filter_torch(image: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    pad = kernel_size // 2
    padded = F.pad(image, (pad, pad, pad, pad), mode="reflect")
    patches = padded.unfold(2, kernel_size, 1).unfold(3, kernel_size, 1)
    patches = patches.contiguous().view(*image.shape, kernel_size * kernel_size)
    return patches.median(dim=-1).values


def _guided_filter_torch(image: torch.Tensor, radius: int = 2, eps: float = 1e-3) -> torch.Tensor:
    size = 2 * radius + 1
    mean_i = F.avg_pool2d(image, kernel_size=size, stride=1, padding=radius)
    mean_p = mean_i
    corr_i = F.avg_pool2d(image * image, kernel_size=size, stride=1, padding=radius)
    corr_ip = corr_i
    var_i = torch.relu(corr_i - mean_i * mean_i)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = F.avg_pool2d(a, kernel_size=size, stride=1, padding=radius)
    mean_b = F.avg_pool2d(b, kernel_size=size, stride=1, padding=radius)
    return mean_a * image + mean_b


def _wiener_filter_torch(image: torch.Tensor, window_size: int = 5) -> torch.Tensor:
    radius = window_size // 2
    local_mean = F.avg_pool2d(image, kernel_size=window_size, stride=1, padding=radius)
    local_sq_mean = F.avg_pool2d(image * image, kernel_size=window_size, stride=1, padding=radius)
    local_var = torch.relu(local_sq_mean - local_mean * local_mean)
    noise = local_var.flatten(start_dim=2).mean(dim=-1, keepdim=True).view(-1, 1, 1, 1)
    gain = torch.relu(local_var - noise) / local_var.clamp_min(noise + 1e-6)
    return local_mean + gain * (image - local_mean)


@lru_cache(maxsize=32)
def _gabor_kernel_torch_cache(scale_tag: str, orientation_deg: int) -> torch.Tensor:
    return torch.from_numpy(_gabor_kernel_np(scale_tag, orientation_deg)).view(1, 1, -1, -1)


def _wavelet_band_torch(image: torch.Tensor, wavelet_name: str, band: str) -> torch.Tensor:
    if wavelet_name == "haar":
        sqrt2_inv = 1.0 / math.sqrt(2.0)
        low = torch.tensor([sqrt2_inv, sqrt2_inv], dtype=image.dtype, device=image.device)
        high = torch.tensor([-sqrt2_inv, sqrt2_inv], dtype=image.dtype, device=image.device)
    elif wavelet_name == "db2":
        low = torch.tensor(
            [
                -0.12940952255126034,
                0.2241438680420134,
                0.8365163037378079,
                0.48296291314453416,
            ],
            dtype=image.dtype,
            device=image.device,
        )
        high = torch.tensor(
            [
                -0.48296291314453416,
                0.8365163037378079,
                -0.2241438680420134,
                -0.12940952255126034,
            ],
            dtype=image.dtype,
            device=image.device,
        )
    else:
        raise ValueError(f"Unsupported wavelet: {wavelet_name}")

    filters = {
        "lh": torch.outer(low, high),
        "hl": torch.outer(high, low),
        "hh": torch.outer(high, high),
    }
    kernel = filters[band].view(1, 1, -1, -1)
    pad_h = kernel.shape[-2] // 2
    pad_w = kernel.shape[-1] // 2
    padded = F.pad(image, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    coeff = F.conv2d(padded, _make_depthwise_kernel(image, kernel), stride=2, groups=image.shape[1])
    return F.interpolate(coeff, size=image.shape[-2:], mode="bilinear", align_corners=False)


def compute_filter_bank_torch(
    image: torch.Tensor,
    filter_bank: list[str] | tuple[str, ...] | None,
    gain: torch.Tensor | None = None,
    read_std: torch.Tensor | None = None,
) -> list[tuple[str, torch.Tensor]]:
    gray = image[:, :1]
    specs = resolve_filter_bank_specs(filter_bank)
    if not specs:
        return []
    if gain is None or read_std is None:
        gain, read_std = estimate_poisson_gaussian_params_torch(gray)

    scharr_x_kernel = gray.new_tensor([[3.0, 0.0, -3.0], [10.0, 0.0, -10.0], [3.0, 0.0, -3.0]]).view(1, 1, 3, 3) / 16.0
    scharr_y_kernel = gray.new_tensor([[3.0, 10.0, 3.0], [0.0, 0.0, 0.0], [-3.0, -10.0, -3.0]]).view(1, 1, 3, 3) / 16.0
    lap_kernel = gray.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)

    responses: list[tuple[str, torch.Tensor]] = []
    for spec in specs:
        if spec == "gat":
            feature = _normalize_feature_torch(generalized_anscombe_transform_torch(gray, gain=gain, read_std=read_std))
        elif spec == "median_3":
            feature = _median_filter_torch(gray, kernel_size=3)
        elif spec == "scharr_x":
            feature = _normalize_signed_feature_torch(_conv2d_same(gray, scharr_x_kernel))
        elif spec == "scharr_y":
            feature = _normalize_signed_feature_torch(_conv2d_same(gray, scharr_y_kernel))
        elif spec == "scharr_mag":
            grad_x = _conv2d_same(gray, scharr_x_kernel)
            grad_y = _conv2d_same(gray, scharr_y_kernel)
            feature = _normalize_feature_torch(torch.sqrt(grad_x.square() + grad_y.square() + 1e-8))
        elif spec == "log_sigma_0p8":
            feature = _normalize_signed_feature_torch(_conv2d_same(_gaussian_blur_torch(gray, sigma=0.8), lap_kernel))
        elif spec == "log_sigma_1p6":
            feature = _normalize_signed_feature_torch(_conv2d_same(_gaussian_blur_torch(gray, sigma=1.6), lap_kernel))
        elif spec == "dog_0p8_1p6":
            feature = _normalize_signed_feature_torch(_gaussian_blur_torch(gray, 0.8) - _gaussian_blur_torch(gray, 1.6))
        elif spec == "dog_1p2_2p4":
            feature = _normalize_signed_feature_torch(_gaussian_blur_torch(gray, 1.2) - _gaussian_blur_torch(gray, 2.4))
        elif spec.startswith("gabor_"):
            _, scale_tag, orient_tag = spec.split("_")
            orientation = int(orient_tag[1:])
            kernel = _gabor_kernel_torch_cache(scale_tag, orientation).to(device=gray.device, dtype=gray.dtype)
            feature = _normalize_signed_feature_torch(_conv2d_same(gray, kernel))
        elif spec.startswith("dwt_"):
            _, wavelet_name, band = spec.split("_")
            feature = _normalize_signed_feature_torch(_wavelet_band_torch(gray, wavelet_name, band))
        elif spec.startswith("local_mean_"):
            window = int(spec.rsplit("_", 1)[-1])
            radius = window // 2
            feature = F.avg_pool2d(gray, kernel_size=window, stride=1, padding=radius)
        elif spec.startswith("local_var_"):
            window = int(spec.rsplit("_", 1)[-1])
            radius = window // 2
            mean = F.avg_pool2d(gray, kernel_size=window, stride=1, padding=radius)
            sq_mean = F.avg_pool2d(gray * gray, kernel_size=window, stride=1, padding=radius)
            feature = _normalize_feature_torch(torch.relu(sq_mean - mean * mean))
        elif spec.startswith("local_std_"):
            window = int(spec.rsplit("_", 1)[-1])
            radius = window // 2
            mean = F.avg_pool2d(gray, kernel_size=window, stride=1, padding=radius)
            sq_mean = F.avg_pool2d(gray * gray, kernel_size=window, stride=1, padding=radius)
            feature = _normalize_feature_torch(torch.sqrt(torch.relu(sq_mean - mean * mean) + 1e-8))
        elif spec == "guided_5":
            feature = _guided_filter_torch(gray, radius=2, eps=1e-3).clamp(0.0, 1.0)
        elif spec == "guided_residual_5":
            feature = _normalize_signed_feature_torch(gray - _guided_filter_torch(gray, radius=2, eps=1e-3))
        elif spec == "wiener_5":
            feature = _wiener_filter_torch(gray, window_size=5).clamp(0.0, 1.0)
        else:
            raise KeyError(f"Unknown filter-bank spec: {spec}")
        responses.append((spec, feature))
    return responses


def estimate_poisson_gaussian_params_torch(
    image: torch.Tensor,
    window_size: int = 7,
    flatness_strength: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    gray = image[:, :1]
    padding = window_size // 2
    local_mean = F.avg_pool2d(gray, kernel_size=window_size, stride=1, padding=padding)
    local_sq_mean = F.avg_pool2d(gray * gray, kernel_size=window_size, stride=1, padding=padding)
    local_var = torch.relu(local_sq_mean - local_mean * local_mean)
    sobel_x = gray.new_tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]).view(1, 1, 3, 3) / 4.0
    sobel_y = gray.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3) / 4.0
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    grad_mag = torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)
    weights = torch.exp(-flatness_strength * _normalize_feature_torch(grad_mag))

    x = local_mean.flatten(start_dim=1)
    y = local_var.flatten(start_dim=1)
    w = weights.flatten(start_dim=1)
    weight_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
    mean_x = (w * x).sum(dim=1, keepdim=True) / weight_sum
    mean_y = (w * y).sum(dim=1, keepdim=True) / weight_sum
    cov_xy = (w * (x - mean_x) * (y - mean_y)).sum(dim=1, keepdim=True)
    var_x = (w * (x - mean_x).square()).sum(dim=1, keepdim=True).clamp_min(1e-6)

    gain = (cov_xy / var_x).clamp(1e-4, 0.25).view(-1, 1, 1, 1)
    read_var = (mean_y - gain.view(-1, 1) * mean_x).clamp(1e-6, 0.02).view(-1, 1, 1, 1)
    read_std = torch.sqrt(read_var)
    return gain, read_std


def estimate_noise_std_map_torch(
    image: torch.Tensor,
    gain: torch.Tensor | None = None,
    read_std: torch.Tensor | None = None,
) -> torch.Tensor:
    gray = image[:, :1]
    if gain is None or read_std is None:
        gain, read_std = estimate_poisson_gaussian_params_torch(gray)
    return torch.sqrt(torch.clamp(gain * gray + read_std.square(), min=1e-8))


def generalized_anscombe_transform_torch(
    image: torch.Tensor,
    gain: torch.Tensor | None = None,
    read_std: torch.Tensor | None = None,
    bias: float = 0.0,
) -> torch.Tensor:
    gray = image[:, :1]
    if gain is None or read_std is None:
        gain, read_std = estimate_poisson_gaussian_params_torch(gray)
    argument = torch.clamp(gain * (gray - bias) + 0.375 * gain.square() + read_std.square(), min=1e-8)
    return (2.0 / gain.clamp_min(1e-6)) * torch.sqrt(argument)


def estimate_degradation_map_torch(
    image: torch.Tensor,
    gain: torch.Tensor | None = None,
    read_std: torch.Tensor | None = None,
) -> torch.Tensor:
    gray = image[:, :1]
    local_mean = F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)
    local_sq_mean = F.avg_pool2d(gray * gray, kernel_size=5, stride=1, padding=2)
    local_var = torch.relu(local_sq_mean - local_mean * local_mean)
    blur_residual = torch.abs(gray - F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1))

    sobel_x = gray.new_tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]).view(1, 1, 3, 3) / 4.0
    sobel_y = gray.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3) / 4.0
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    grad_mag = torch.sqrt(grad_x.square() + grad_y.square() + 1e-8)
    noise_std = estimate_noise_std_map_torch(gray, gain=gain, read_std=read_std)

    return torch.clamp(
        0.30 * _normalize_feature_torch(local_var)
        + 0.25 * _normalize_feature_torch(blur_residual)
        + 0.20 * _normalize_feature_torch(grad_mag)
        + 0.25 * _normalize_feature_torch(noise_std),
        0.0,
        1.0,
    )


def prepare_model_inputs(
    lr: torch.Tensor,
    use_degradation_map: bool = False,
    append_noise_map: bool = False,
    append_gat_input: bool = False,
    filter_bank: list[str] | tuple[str, ...] | None = None,
) -> torch.Tensor:
    features = [lr]
    gain = read_std = None
    if use_degradation_map or append_noise_map or append_gat_input or filter_bank:
        gain, read_std = estimate_poisson_gaussian_params_torch(lr[:, :1])
    if use_degradation_map:
        features.append(estimate_degradation_map_torch(lr, gain=gain, read_std=read_std))
    if append_noise_map:
        features.append(estimate_noise_std_map_torch(lr, gain=gain, read_std=read_std))
    if append_gat_input:
        features.append(generalized_anscombe_transform_torch(lr, gain=gain, read_std=read_std))
    if filter_bank:
        features.extend([feature for _, feature in compute_filter_bank_torch(lr, filter_bank, gain=gain, read_std=read_std)])
    if len(features) == 1:
        return lr
    return torch.cat(features, dim=1)


class RestorationTrainDataset(Dataset):
    def __init__(
        self,
        gt_dir: str | Path,
        lr_dir: str | Path,
        sample_ids: list[str],
        patch_size_hr: int = 256,
        patch_sizes_hr: list[int] | None = None,
        scale: int = 2,
        augment: bool = True,
        synthetic_prob: float = 0.0,
        lr_aug_prob: float = 0.0,
        hard_patch_mining: bool = False,
        hard_patch_candidates: int = 8,
        hard_patch_score_power: float = 1.5,
        return_bucket: bool = False,
    ) -> None:
        self.gt_dir = Path(gt_dir)
        self.lr_dir = Path(lr_dir)
        self.sample_ids = sample_ids
        self.patch_size_hr = patch_size_hr
        self.patch_sizes_hr = patch_sizes_hr or []
        self.scale = scale
        self.augment = augment
        self.synthetic_prob = synthetic_prob
        self.lr_aug_prob = lr_aug_prob
        self.hard_patch_mining = hard_patch_mining
        self.hard_patch_candidates = hard_patch_candidates
        self.hard_patch_score_power = hard_patch_score_power
        self.return_bucket = return_bucket

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample_id = self.sample_ids[index]
        gt = np.load(self.gt_dir / f"{sample_id}.npy").astype(np.float32)
        lr_real = np.load(self.lr_dir / f"{sample_id}.npy").astype(np.float32)
        bucket = classify_image_bucket(lr_real)

        if self.synthetic_prob > 0 and np.random.rand() < self.synthetic_prob:
            lr = synthesize_lr_from_gt(gt, scale=self.scale)
        else:
            lr = lr_real
            if self.lr_aug_prob > 0 and np.random.rand() < self.lr_aug_prob:
                lr = augment_existing_lr(lr)

        patch_size_hr = self.patch_size_hr
        if self.patch_sizes_hr:
            patch_size_hr = int(np.random.choice(self.patch_sizes_hr))

        gt, lr = _random_crop_pair(
            gt,
            lr,
            patch_size_hr,
            self.scale,
            hard_patch_mining=self.hard_patch_mining and patch_size_hr > 0,
            hard_patch_candidates=self.hard_patch_candidates,
            hard_patch_score_power=self.hard_patch_score_power,
        )
        if self.augment:
            gt, lr = _random_pair_geometry(gt, lr)

        sample: dict[str, torch.Tensor | str] = {
            "id": sample_id,
            "lr": torch.from_numpy(lr[None, ...].astype(np.float32)),
            "gt": torch.from_numpy(gt[None, ...].astype(np.float32)),
        }
        if self.return_bucket:
            sample["bucket"] = bucket
        return sample


class RestorationTestDataset(Dataset):
    def __init__(self, lr_dir: str | Path) -> None:
        self.lr_paths = sorted(Path(lr_dir).glob("*.npy"))

    def __len__(self) -> int:
        return len(self.lr_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        path = self.lr_paths[index]
        lr = np.load(path).astype(np.float32)
        return {
            "id": path.stem,
            "lr": torch.from_numpy(lr[None, ...]),
        }
