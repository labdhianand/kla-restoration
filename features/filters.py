from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pywt
from scipy.ndimage import gaussian_filter, uniform_filter


def _nearest_odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _clamp_int(value: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(value))))


def _robust_percentile_normalize(image: np.ndarray, p_lo: float = 0.5, p_hi: float = 99.5) -> np.ndarray:
    low = float(np.percentile(image, p_lo))
    high = float(np.percentile(image, p_hi))
    if high - low < 1e-6:
        return np.clip(image - low, 0.0, 1.0).astype(np.float32)
    return np.clip((image - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _robust_std(image: np.ndarray) -> float:
    q25 = float(np.percentile(image, 25.0))
    q75 = float(np.percentile(image, 75.0))
    iqr = q75 - q25
    return max(iqr / 1.349, 1e-6)


def _to_luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    if image.ndim != 3:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    rgb = image[:, :, :3].astype(np.float32)
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def _ensure_channel_first(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image[None, ...].astype(np.float32)
    if image.ndim == 3:
        return np.transpose(image, (2, 0, 1)).astype(np.float32)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def _guided_filter(image: np.ndarray, radius: int, eps: float) -> np.ndarray:
    size = 2 * radius + 1
    mean_i = uniform_filter(image, size=size, mode="reflect")
    corr_i = uniform_filter(image * image, size=size, mode="reflect")
    var_i = np.clip(corr_i - mean_i * mean_i, 0.0, None)
    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    mean_a = uniform_filter(a, size=size, mode="reflect")
    mean_b = uniform_filter(b, size=size, mode="reflect")
    return (mean_a * image + mean_b).astype(np.float32)


def _scharr_magnitude(image: np.ndarray) -> np.ndarray:
    grad_x = cv2.Scharr(image, cv2.CV_32F, 1, 0)
    grad_y = cv2.Scharr(image, cv2.CV_32F, 0, 1)
    mag = np.hypot(grad_x, grad_y).astype(np.float32)
    scale = float(np.percentile(mag, 99.0))
    return np.clip(mag / max(scale, 1e-6), 0.0, 1.0).astype(np.float32)


def _difference_of_gaussians(image: np.ndarray, sigma1: float, sigma2: float) -> np.ndarray:
    dog = gaussian_filter(image, sigma=sigma1, mode="reflect") - gaussian_filter(image, sigma=sigma2, mode="reflect")
    std = _robust_std(dog)
    return np.clip(dog / std, -3.0, 3.0).astype(np.float32)


def _local_variance(image: np.ndarray, kernel_size: int) -> np.ndarray:
    mean = uniform_filter(image, size=kernel_size, mode="reflect")
    sq_mean = uniform_filter(image * image, size=kernel_size, mode="reflect")
    var = np.clip(sq_mean - mean * mean, 0.0, None)
    var = np.log1p(var)
    return _robust_percentile_normalize(var, 0.5, 99.5)


def _dwt_lh(image: np.ndarray) -> np.ndarray:
    _, (lh, _, _) = pywt.dwt2(image, "haar")
    up = cv2.resize(lh.astype(np.float32), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    std = _robust_std(up)
    return np.clip(up / std, -3.0, 3.0).astype(np.float32)


@dataclass
class FeatureConfig:
    keep_rgb: bool = False
    use_dwt_lh: bool = False
    ablation: str = "a4"
    save_debug_maps: bool = False
    normalize_target: bool = True
    guided_eps: float = 1e-3
    residual_clip: float = 3.0
    dog_clip: float = 3.0
    dwt_clip: float = 3.0
    raw_mode: str = "robust"
    use_clip_masks: bool = False
    use_local_mean: bool = False
    use_pg_noise_map: bool = False
    pg_gain: float = 0.0257
    pg_read_var: float = 0.00238

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureConfig":
        return cls(
            keep_rgb=bool(payload.get("keep_rgb", False)),
            use_dwt_lh=bool(payload.get("use_dwt_lh", False)),
            ablation=str(payload.get("ablation", "a4")).lower(),
            save_debug_maps=bool(payload.get("save_debug_maps", False)),
            normalize_target=bool(payload.get("normalize_target", True)),
            guided_eps=float(payload.get("guided_eps", 1e-3)),
            residual_clip=float(payload.get("residual_clip", 3.0)),
            dog_clip=float(payload.get("dog_clip", 3.0)),
            dwt_clip=float(payload.get("dwt_clip", 3.0)),
            raw_mode=str(payload.get("raw_mode", "robust")).lower(),
            use_clip_masks=bool(payload.get("use_clip_masks", False)),
            use_local_mean=bool(payload.get("use_local_mean", False)),
            use_pg_noise_map=bool(payload.get("use_pg_noise_map", False)),
            pg_gain=float(payload.get("pg_gain", 0.0257)),
            pg_read_var=float(payload.get("pg_read_var", 0.00238)),
        )


def feature_channel_names(config: FeatureConfig) -> list[str]:
    ablation = config.ablation.lower()
    names = ["x_raw"]
    if ablation in {"a1", "a2", "a3", "a4", "a5"}:
        names.extend(["guided_base", "guided_residual"])
    if ablation in {"a2", "a3", "a4", "a5"}:
        names.append("scharr_magnitude")
    if ablation in {"a3", "a4", "a5"}:
        names.append("dog")
    if ablation in {"a4", "a5"}:
        names.append("local_var")
    if ablation == "a5" or config.use_dwt_lh:
        names.append("dwt_lh")
    if config.use_local_mean:
        names.append("local_mean")
    if config.use_pg_noise_map:
        names.append("pg_noise_std")
    if config.use_clip_masks:
        names.extend(["clip_low_mask", "clip_high_mask"])
    return names


class FeatureExtractor:
    def __init__(self, config: FeatureConfig) -> None:
        self.config = config

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self.config), sort_keys=True)
        return hashlib.md5(payload.encode("utf-8")).hexdigest()[:10]

    def prepare_image(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        image = image.astype(np.float32)
        if image.ndim == 3 and image.shape[2] == 4:
            image = image[:, :, :3]
        gray = _to_luminance(image)
        gray_clipped = np.clip(gray, 0.0, 1.0).astype(np.float32)
        gray_norm = _robust_percentile_normalize(gray)
        if self.config.keep_rgb and image.ndim == 3:
            channels = []
            for idx in range(image.shape[2]):
                channel = image[:, :, idx]
                if self.config.raw_mode == "clipped":
                    channels.append(np.clip(channel, 0.0, 1.0).astype(np.float32))
                else:
                    channels.append(_robust_percentile_normalize(channel))
            raw = np.stack(channels, axis=2).astype(np.float32)
        else:
            raw_gray = gray_clipped if self.config.raw_mode == "clipped" else gray_norm
            raw = raw_gray[:, :, None]
        analytic_gray = gray_clipped if self.config.raw_mode == "clipped" else gray_norm
        return raw.astype(np.float32), analytic_gray.astype(np.float32)

    def prepare_target(self, image: np.ndarray) -> np.ndarray:
        raw, gray = self.prepare_image(image)
        if self.config.keep_rgb and raw.ndim == 3 and raw.shape[2] == 3:
            return raw.astype(np.float32) if self.config.normalize_target else np.clip(image.astype(np.float32), 0.0, 1.0)
        target = gray.astype(np.float32)
        return target[:, :, None] if self.config.normalize_target else np.clip(_to_luminance(image), 0.0, 1.0)[:, :, None]

    def compute_features(self, image: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        image = image.astype(np.float32)
        gray_original = _to_luminance(image)
        gray_clipped = np.clip(gray_original, 0.0, 1.0).astype(np.float32)
        x_raw, gray = self.prepare_image(image)
        height, width = gray.shape
        size = min(height, width)
        r_guided = _clamp_int(0.01 * size, 2, 12)
        k_var = _nearest_odd(_clamp_int(0.02 * size, 5, 21))
        sigma1 = max(0.8, min(2.0, 0.0035 * size))
        sigma2 = 2.0 * sigma1

        guided_base = np.clip(_guided_filter(gray, radius=r_guided, eps=self.config.guided_eps), 0.0, 1.0)
        guided_residual = gray - guided_base
        guided_residual = np.clip(guided_residual / _robust_std(guided_residual), -self.config.residual_clip, self.config.residual_clip)
        scharr_mag = _scharr_magnitude(gray)
        dog = np.clip(_difference_of_gaussians(gray, sigma1=sigma1, sigma2=sigma2), -self.config.dog_clip, self.config.dog_clip)
        local_var = _local_variance(gray, kernel_size=k_var)
        local_mean = np.clip(uniform_filter(gray_clipped, size=k_var, mode="reflect"), 0.0, 1.0).astype(np.float32)
        pg_noise_std = np.sqrt(np.clip(self.config.pg_gain * local_mean + self.config.pg_read_var, 1e-8, None)).astype(np.float32)
        pg_noise_std = (pg_noise_std / max(float(pg_noise_std.max()), 1e-6)).astype(np.float32)
        clip_low_mask = (gray_original < 0.0).astype(np.float32)
        clip_high_mask = (gray_original > 1.0).astype(np.float32)

        feature_maps: dict[str, np.ndarray] = {
            "x_raw": gray.astype(np.float32),
            "guided_base": guided_base.astype(np.float32),
            "guided_residual": guided_residual.astype(np.float32),
            "scharr_magnitude": scharr_mag.astype(np.float32),
            "dog": dog.astype(np.float32),
            "local_var": local_var.astype(np.float32),
        }
        if self.config.use_dwt_lh or self.config.ablation.lower() == "a5":
            feature_maps["dwt_lh"] = np.clip(_dwt_lh(gray), -self.config.dwt_clip, self.config.dwt_clip).astype(np.float32)
        if self.config.use_local_mean:
            feature_maps["local_mean"] = local_mean
        if self.config.use_pg_noise_map:
            feature_maps["pg_noise_std"] = pg_noise_std
        if self.config.use_clip_masks:
            feature_maps["clip_low_mask"] = clip_low_mask
            feature_maps["clip_high_mask"] = clip_high_mask

        raw_channels = _ensure_channel_first(x_raw)
        analytic_channels = [feature_maps[name][None, ...] for name in feature_channel_names(self.config)[1:]]
        stacked = np.concatenate([raw_channels] + analytic_channels, axis=0).astype(np.float32)
        return stacked, feature_maps

    def cache_payload(self, image: np.ndarray) -> dict[str, np.ndarray]:
        features, maps = self.compute_features(image)
        payload = {"features": features.astype(np.float32)}
        for key, value in maps.items():
            payload[key] = value.astype(np.float32)
        return payload
