#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed

if not hasattr(torch, "xpu"):
    class _TorchXPUShim:
        @staticmethod
        def empty_cache() -> None:
            return None

        @staticmethod
        def device_count() -> int:
            return 0

        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def current_device() -> int:
            return 0

        def __getattr__(self, _name: str) -> Any:
            return lambda *args, **kwargs: None

    torch.xpu = _TorchXPUShim()  # type: ignore[attr-defined]

from diffusers import (
    ControlNetModel,
    DDPMScheduler,
    StableDiffusionAdapterPipeline,
    StableDiffusionControlNetImg2ImgPipeline,
    T2IAdapter,
)
from PIL import Image
from scipy.ndimage import median_filter
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.noise2vst import HybridVSTPreprocessor


DEFAULT_PROMPT = (
    "clean grayscale scientific image, denoised, sharp edges, faithful structure, "
    "high detail, artifact-free, monochrome"
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def _resolve_sample_ids(split_file: Path, split_section: str, max_samples: int) -> list[str]:
    payload = _load_json(split_file)
    values = payload.get(split_section)
    if not isinstance(values, list):
        raise ValueError(f"Split section '{split_section}' missing from {split_file}")
    sample_ids = [str(item) for item in values]
    if max_samples > 0:
        sample_ids = sample_ids[:max_samples]
    return sample_ids


def _clip01(image: np.ndarray) -> np.ndarray:
    return np.clip(image.astype(np.float32), 0.0, 1.0)


def _upsample(image: np.ndarray, scale: int) -> np.ndarray:
    h, w = image.shape
    return cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC).astype(np.float32)


def _make_edge_map(image: np.ndarray, median_size: int, canny_low: int, canny_high: int) -> tuple[np.ndarray, np.ndarray]:
    filtered = median_filter(image, size=median_size, mode="nearest").astype(np.float32)
    image_u8 = (np.clip(filtered, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    edges = cv2.Canny(image_u8, threshold1=canny_low, threshold2=canny_high)
    edge_rgb = np.repeat(edges[..., None], 3, axis=2)
    return filtered, edge_rgb


def _from_pretrained_with_fallback(factory: Any, model_id: str, **kwargs: Any) -> Any:
    attempts = [
        {"variant": "fp16", "use_safetensors": True},
        {"use_safetensors": True},
        {},
    ]
    errors: list[str] = []
    for extra in attempts:
        try:
            return factory.from_pretrained(model_id, **kwargs, **extra)
        except Exception as exc:
            errors.append(f"{extra or {'default': True}} -> {exc}")
    joined = "\n".join(errors)
    raise RuntimeError(f"Unable to load model '{model_id}'. Attempts:\n{joined}")


@dataclass
class Sample:
    sample_id: str
    target: torch.Tensor
    condition: torch.Tensor
    latents: torch.Tensor | None = None


class PairedDiffusionDataset(Dataset[Sample]):
    def __init__(
        self,
        sample_ids: list[str],
        lr_dir: Path,
        gt_dir: Path,
        backend: str,
        scale: int,
        median_size: int,
        canny_low: int,
        canny_high: int,
        conditioning_mode: str,
        vst_checkpoint: str,
        condition_stack: str,
        condition_cache_dir: Path | None = None,
        latent_cache_dir: Path | None = None,
    ) -> None:
        self.sample_ids = sample_ids
        self.lr_dir = lr_dir
        self.gt_dir = gt_dir
        self.backend = backend
        self.scale = scale
        self.median_size = median_size
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.conditioning_mode = conditioning_mode
        self.vst_checkpoint = vst_checkpoint
        self.condition_stack = condition_stack
        self.condition_cache_dir = condition_cache_dir
        self.latent_cache_dir = latent_cache_dir
        self._vst_preprocessor: HybridVSTPreprocessor | None = None

    def _get_vst_preprocessor(self) -> HybridVSTPreprocessor:
        if not self.vst_checkpoint:
            raise ValueError("--vst-checkpoint is required when --conditioning-mode hybrid_vst")
        if self._vst_preprocessor is None:
            self._vst_preprocessor = HybridVSTPreprocessor.from_checkpoint(self.vst_checkpoint, device="cpu")
        return self._vst_preprocessor

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _condition_cache_path(self, sample_id: str) -> Path | None:
        if self.condition_cache_dir is None:
            return None
        key = f"{self.backend}_{self.conditioning_mode}_{self.condition_stack}_s{self.scale}_c{self.canny_low}_{self.canny_high}"
        return self.condition_cache_dir / key / f"{sample_id}.npz"

    def _latent_cache_path(self, sample_id: str) -> Path | None:
        if self.latent_cache_dir is None:
            return None
        return self.latent_cache_dir / f"{sample_id}.pt"

    def _load_or_create_condition(self, sample_id: str, lr_up: np.ndarray) -> np.ndarray:
        cache_path = self._condition_cache_path(sample_id)
        if cache_path is not None and cache_path.exists():
            return np.load(cache_path)["condition"].astype(np.float32)

        if self.conditioning_mode == "hybrid_vst":
            vst_result = self._get_vst_preprocessor().process(
                lr_up,
                canny_low=self.canny_low,
                canny_high=self.canny_high,
            )
            edge_rgb = vst_result.edge_rgb
            hybrid_rgb = (np.clip(vst_result.condition_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        else:
            _, edge_rgb = _make_edge_map(
                lr_up,
                median_size=self.median_size,
                canny_low=self.canny_low,
                canny_high=self.canny_high,
            )
            hybrid_rgb = edge_rgb

        if self.backend == "controlnet":
            if self.conditioning_mode == "hybrid_vst" and self.condition_stack == "hybrid":
                condition = hybrid_rgb.astype(np.float32) / 255.0
            else:
                condition = edge_rgb.astype(np.float32) / 255.0
        else:
            condition = (edge_rgb[..., :1].astype(np.float32)) / 255.0

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.{random.randint(0, 1_000_000)}.tmp.npz")
            np.savez_compressed(tmp_path, condition=condition.astype(np.float32))
            tmp_path.replace(cache_path)
        return condition.astype(np.float32)

    def __getitem__(self, index: int) -> Sample:
        sample_id = self.sample_ids[index]
        lr = _clip01(np.load(self.lr_dir / f"{sample_id}.npy").astype(np.float32))
        gt = _clip01(np.load(self.gt_dir / f"{sample_id}.npy").astype(np.float32))

        lr_up = _upsample(lr, scale=self.scale)
        target = np.repeat(gt[..., None], 3, axis=2)
        condition = self._load_or_create_condition(sample_id, lr_up)

        target_tensor = torch.from_numpy(target).permute(2, 0, 1).contiguous()
        condition_tensor = torch.from_numpy(condition).permute(2, 0, 1).contiguous()
        latents = None
        latent_path = self._latent_cache_path(sample_id)
        if latent_path is not None and latent_path.exists():
            latents = torch.load(latent_path, map_location="cpu").float()
        return Sample(sample_id=sample_id, target=target_tensor, condition=condition_tensor, latents=latents)


def _collate(batch: list[Sample]) -> dict[str, torch.Tensor]:
    result: dict[str, Any] = {
        "sample_ids": [item.sample_id for item in batch],
        "target": torch.stack([item.target for item in batch]),
        "condition": torch.stack([item.condition for item in batch]),
    }
    if all(item.latents is not None for item in batch):
        result["latents"] = torch.stack([item.latents for item in batch if item.latents is not None])
    return result


def _warmup_collate(batch: list[Sample]) -> list[str]:
    return [item.sample_id for item in batch]


def _prediction_target(noise_scheduler: DDPMScheduler, latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    prediction_type = getattr(noise_scheduler.config, "prediction_type", "epsilon")
    if prediction_type == "epsilon":
        return noise
    if prediction_type == "v_prediction":
        return noise_scheduler.get_velocity(latents, noise, timesteps)
    raise ValueError(f"Unsupported prediction type: {prediction_type}")


class LoRALinear(nn.Module):
    """Low-rank residual adapter for a frozen Linear layer, following LoRA's BA update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.lora_down = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.base.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_x = x.to(dtype=self.lora_down.weight.dtype)
        lora_out = self.lora_up(self.lora_down(lora_x)).to(dtype=base_out.dtype)
        return base_out + lora_out * self.scale


def _apply_unet_lora(unet: nn.Module, rank: int, alpha: float, target_suffixes: tuple[str, ...]) -> int:
    replaced = 0

    def visit(module: nn.Module, prefix: str) -> None:
        nonlocal replaced
        for child_name, child in list(module.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and any(full_name.endswith(suffix) for suffix in target_suffixes):
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced += 1
            else:
                visit(child, full_name)

    visit(unet, "")
    return replaced


def _lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for child in module.modules():
        if isinstance(child, LoRALinear):
            params.extend([child.lora_down.weight, child.lora_up.weight])
    return params


def _keep_lora_trainable_fp32(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, LoRALinear):
            child.lora_down.float()
            child.lora_up.float()


def _save_unet_lora(unet: nn.Module, path: Path, metadata: dict[str, Any]) -> None:
    state: dict[str, torch.Tensor] = {}
    for name, module in unet.named_modules():
        if isinstance(module, LoRALinear):
            state[f"{name}.lora_down.weight"] = module.lora_down.weight.detach().cpu()
            state[f"{name}.lora_up.weight"] = module.lora_up.weight.detach().cpu()
    if not state:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "metadata": metadata}, path)


def _snr_weights(noise_scheduler: DDPMScheduler, timesteps: torch.Tensor, gamma: float) -> torch.Tensor:
    if gamma <= 0.0:
        return torch.ones_like(timesteps, dtype=torch.float32)
    alphas = noise_scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)
    alpha_t = alphas[timesteps].clamp(1e-8, 1.0)
    snr = alpha_t / (1.0 - alpha_t).clamp_min(1e-8)
    return torch.minimum(snr, torch.full_like(snr, float(gamma))) / snr.clamp_min(1e-8)


def _predict_x0(
    noise_scheduler: DDPMScheduler,
    noisy_latents: torch.Tensor,
    model_pred: torch.Tensor,
    timesteps: torch.Tensor,
) -> torch.Tensor:
    prediction_type = getattr(noise_scheduler.config, "prediction_type", "epsilon")
    alphas = noise_scheduler.alphas_cumprod.to(device=timesteps.device, dtype=noisy_latents.dtype)
    alpha_t = alphas[timesteps].view(-1, 1, 1, 1).clamp(1e-8, 1.0)
    sigma_t = (1.0 - alpha_t).clamp_min(1e-8).sqrt()
    sqrt_alpha_t = alpha_t.sqrt()
    if prediction_type == "epsilon":
        return (noisy_latents - sigma_t * model_pred) / sqrt_alpha_t
    if prediction_type == "v_prediction":
        return sqrt_alpha_t * noisy_latents - sigma_t * model_pred
    raise ValueError(f"Unsupported prediction type: {prediction_type}")


def _scharr_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_gray = pred.mean(dim=1, keepdim=True)
    target_gray = target.mean(dim=1, keepdim=True)
    kernel_x = torch.tensor([[3.0, 0.0, -3.0], [10.0, 0.0, -10.0], [3.0, 0.0, -3.0]], device=pred.device, dtype=pred.dtype).view(1, 1, 3, 3) / 16.0
    kernel_y = kernel_x.transpose(-1, -2)
    pred_x = F.conv2d(F.pad(pred_gray, (1, 1, 1, 1), mode="reflect"), kernel_x)
    pred_y = F.conv2d(F.pad(pred_gray, (1, 1, 1, 1), mode="reflect"), kernel_y)
    target_x = F.conv2d(F.pad(target_gray, (1, 1, 1, 1), mode="reflect"), kernel_x)
    target_y = F.conv2d(F.pad(target_gray, (1, 1, 1, 1), mode="reflect"), kernel_y)
    return F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)


def _image_metrics(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pred = pred.detach().float().clamp(0.0, 1.0)
    target = target.detach().float().clamp(0.0, 1.0)
    mse = ((pred - target) ** 2).flatten(1).mean(dim=1).clamp_min(1e-12)
    psnr = -10.0 * torch.log10(mse)
    mu_x = pred.mean(dim=(-1, -2), keepdim=True)
    mu_y = target.mean(dim=(-1, -2), keepdim=True)
    var_x = ((pred - mu_x) ** 2).mean(dim=(-1, -2), keepdim=True)
    var_y = ((target - mu_y) ** 2).mean(dim=(-1, -2), keepdim=True)
    cov = ((pred - mu_x) * (target - mu_y)).mean(dim=(-1, -2), keepdim=True)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)).clamp_min(1e-12)
    return psnr, ssim.flatten(1).mean(dim=1)


def _build_components(args: argparse.Namespace) -> tuple[str, Any, Any, Any, Any, Any]:
    common_kwargs: dict[str, Any] = {
        "cache_dir": args.cache_dir,
        "local_files_only": args.local_files_only,
    }
    if args.backend == "controlnet":
        controlnet = _from_pretrained_with_fallback(ControlNetModel, args.control_model, **common_kwargs)
        pipe = _from_pretrained_with_fallback(
            StableDiffusionControlNetImg2ImgPipeline,
            args.base_model,
            controlnet=controlnet,
            safety_checker=None,
            requires_safety_checker=False,
            **common_kwargs,
        )
        trainable = controlnet
    else:
        adapter = _from_pretrained_with_fallback(T2IAdapter, args.adapter_model, **common_kwargs)
        pipe = _from_pretrained_with_fallback(
            StableDiffusionAdapterPipeline,
            args.base_model,
            adapter=adapter,
            safety_checker=None,
            requires_safety_checker=False,
            **common_kwargs,
        )
        trainable = adapter

    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    return args.backend, pipe, trainable, noise_scheduler, pipe.unet, pipe.vae


@dataclass
class DiffusionForward:
    loss: torch.Tensor
    diffusion_loss: torch.Tensor
    latent_l1: torch.Tensor
    decoded_loss: torch.Tensor
    model_pred: torch.Tensor
    latents: torch.Tensor
    noisy_latents: torch.Tensor
    timesteps: torch.Tensor
    pixel_values: torch.Tensor


def _sample_timesteps(args: argparse.Namespace, batch_size: int, device: torch.device, num_train_timesteps: int) -> torch.Tensor:
    min_t = max(0, int(args.min_timestep))
    max_t = min(num_train_timesteps - 1, int(args.max_timestep))
    if max_t <= min_t:
        raise ValueError("--max-timestep must be greater than --min-timestep")
    timesteps = torch.randint(min_t, max_t + 1, (batch_size,), device=device).long()
    if args.low_timestep_prob > 0.0:
        low_max = min(max_t, max(min_t + 1, int(args.low_timestep_max)))
        mask = torch.rand((batch_size,), device=device) < float(args.low_timestep_prob)
        low = torch.randint(min_t, low_max + 1, (batch_size,), device=device).long()
        timesteps = torch.where(mask, low, timesteps)
    return timesteps


def _get_latents(
    *,
    batch: dict[str, Any],
    vae: Any,
    pixel_values: torch.Tensor,
    weight_dtype: torch.dtype,
) -> torch.Tensor:
    if "latents" in batch:
        return batch["latents"].to(device=pixel_values.device, dtype=weight_dtype)
    latents = vae.encode(pixel_values).latent_dist.sample()
    return latents * vae.config.scaling_factor


def _forward_and_loss(
    *,
    args: argparse.Namespace,
    batch: dict[str, Any],
    trainable_model: Any,
    unet: Any,
    vae: Any,
    text_encoder: Any,
    input_ids: torch.Tensor,
    noise_scheduler: DDPMScheduler,
    weight_dtype: torch.dtype,
    fixed_timestep: int | None = None,
) -> DiffusionForward:
    pixel_values = batch["target"].to(dtype=weight_dtype) * 2.0 - 1.0
    condition = batch["condition"].to(dtype=weight_dtype)
    batch_size = pixel_values.shape[0]

    with torch.no_grad():
        latents = _get_latents(batch=batch, vae=vae, pixel_values=pixel_values, weight_dtype=weight_dtype)
        noise = torch.randn_like(latents)
        if fixed_timestep is None:
            timesteps = _sample_timesteps(args, batch_size, latents.device, noise_scheduler.config.num_train_timesteps)
        else:
            value = max(0, min(noise_scheduler.config.num_train_timesteps - 1, int(fixed_timestep)))
            timesteps = torch.full((batch_size,), value, device=latents.device, dtype=torch.long)
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
        encoder_hidden_states = text_encoder(input_ids[:batch_size], return_dict=False)[0]

    if args.backend == "controlnet":
        down_residuals, mid_residual = trainable_model(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=condition,
            conditioning_scale=1.0,
            return_dict=False,
        )
        model_pred = unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down_residuals,
            mid_block_additional_residual=mid_residual,
            return_dict=False,
        )[0]
    else:
        intrablock_residuals = trainable_model(condition)
        model_pred = unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            down_intrablock_additional_residuals=intrablock_residuals,
            return_dict=False,
        )[0]

    target = _prediction_target(noise_scheduler, latents, noise, timesteps)
    per_item_loss = F.mse_loss(model_pred.float(), target.float(), reduction="none").mean(dim=(1, 2, 3))
    weights = _snr_weights(noise_scheduler, timesteps, args.snr_gamma).to(device=per_item_loss.device)
    diffusion_loss = (per_item_loss * weights).mean()

    pred_x0 = _predict_x0(noise_scheduler, noisy_latents, model_pred, timesteps)
    latent_l1 = F.l1_loss(pred_x0.float(), latents.float())
    decoded_loss = torch.zeros((), device=latents.device, dtype=torch.float32)
    if args.decoded_image_loss_weight > 0.0:
        decoded = vae.decode((pred_x0 / vae.config.scaling_factor).to(dtype=weight_dtype)).sample
        decoded = (decoded.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        target_img = (pixel_values.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        decoded_loss = _scharr_gradient_loss(decoded, target_img)

    loss = diffusion_loss + float(args.x0_latent_loss_weight) * latent_l1 + float(args.decoded_image_loss_weight) * decoded_loss
    return DiffusionForward(
        loss=loss,
        diffusion_loss=diffusion_loss.detach(),
        latent_l1=latent_l1.detach(),
        decoded_loss=decoded_loss.detach(),
        model_pred=model_pred,
        latents=latents,
        noisy_latents=noisy_latents,
        timesteps=timesteps,
        pixel_values=pixel_values,
    )


def _evaluate(
    *,
    accelerator: Accelerator,
    args: argparse.Namespace,
    dataloader: DataLoader,
    trainable_model: Any,
    unet: Any,
    vae: Any,
    text_encoder: Any,
    input_ids: torch.Tensor,
    noise_scheduler: DDPMScheduler,
    weight_dtype: torch.dtype,
) -> dict[str, float]:
    trainable_model.eval()
    unet.eval()
    losses: list[torch.Tensor] = []
    latent_l1s: list[torch.Tensor] = []
    psnrs: list[torch.Tensor] = []
    ssims: list[torch.Tensor] = []
    progress = tqdm(dataloader, disable=not accelerator.is_local_main_process, desc="val")
    with torch.no_grad():
        for batch_index, batch in enumerate(progress):
            with accelerator.autocast():
                out = _forward_and_loss(
                    args=args,
                    batch=batch,
                    trainable_model=trainable_model,
                    unet=unet,
                    vae=vae,
                    text_encoder=text_encoder,
                    input_ids=input_ids,
                    noise_scheduler=noise_scheduler,
                    weight_dtype=weight_dtype,
                    fixed_timestep=args.eval_fixed_timestep if args.eval_fixed_timestep >= 0 else None,
                )
            gathered = accelerator.gather_for_metrics(out.loss.detach().unsqueeze(0))
            losses.append(gathered.cpu())
            latent_l1s.append(accelerator.gather_for_metrics(out.latent_l1.detach().unsqueeze(0)).cpu())

            if args.metric_val_batches <= 0 or batch_index < args.metric_val_batches:
                pred_x0 = _predict_x0(noise_scheduler, out.noisy_latents, out.model_pred, out.timesteps)
                decoded = vae.decode((pred_x0 / vae.config.scaling_factor).to(dtype=weight_dtype)).sample
                decoded = (decoded.float() * 0.5 + 0.5).clamp(0.0, 1.0)
                target_img = (out.pixel_values.float() * 0.5 + 0.5).clamp(0.0, 1.0)
                psnr, ssim = _image_metrics(decoded.mean(dim=1, keepdim=True), target_img.mean(dim=1, keepdim=True))
                psnrs.append(accelerator.gather_for_metrics(psnr).cpu())
                ssims.append(accelerator.gather_for_metrics(ssim).cpu())

    if not losses:
        return {"val_loss": float("nan"), "val_latent_l1": float("nan"), "val_psnr": float("nan"), "val_ssim": float("nan")}
    result = {
        "val_loss": float(torch.cat(losses).mean().item()),
        "val_latent_l1": float(torch.cat(latent_l1s).mean().item()),
        "val_psnr": float(torch.cat(psnrs).mean().item()) if psnrs else float("nan"),
        "val_ssim": float(torch.cat(ssims).mean().item()) if ssims else float("nan"),
    }
    return result


def _write_history(history_path: Path, rows: list[dict[str, float]]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["epoch", "train_loss", "val_loss", "val_latent_l1", "val_psnr", "val_ssim", "lr"]
    with history_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _precompute_condition_cache(dataset: PairedDiffusionDataset, desc: str, num_workers: int) -> None:
    if dataset.condition_cache_dir is None:
        return
    pending_ids = [sample_id for sample_id in dataset.sample_ids if not dataset._condition_cache_path(sample_id).exists()]
    if not pending_ids:
        return

    if num_workers <= 0:
        for sample_id in tqdm(pending_ids, desc=desc):
            lr = _clip01(np.load(dataset.lr_dir / f"{sample_id}.npy").astype(np.float32))
            lr_up = _upsample(lr, scale=dataset.scale)
            dataset._load_or_create_condition(sample_id, lr_up)
        return

    warmup_dataset = PairedDiffusionDataset(
        sample_ids=pending_ids,
        lr_dir=dataset.lr_dir,
        gt_dir=dataset.gt_dir,
        backend=dataset.backend,
        scale=dataset.scale,
        median_size=dataset.median_size,
        canny_low=dataset.canny_low,
        canny_high=dataset.canny_high,
        conditioning_mode=dataset.conditioning_mode,
        vst_checkpoint=dataset.vst_checkpoint,
        condition_stack=dataset.condition_stack,
        condition_cache_dir=dataset.condition_cache_dir,
        latent_cache_dir=None,
    )
    warmup_loader = DataLoader(
        warmup_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=False,
        collate_fn=_warmup_collate,
    )
    for _ in tqdm(warmup_loader, total=len(warmup_dataset), desc=desc):
        pass


def _precompute_latent_cache(
    *,
    accelerator: Accelerator,
    args: argparse.Namespace,
    sample_ids: list[str],
    vae: Any,
    weight_dtype: torch.dtype,
) -> None:
    if not args.cache_latents:
        return
    latent_dir = Path(args.latent_cache_dir)
    latent_dir.mkdir(parents=True, exist_ok=True)
    rank = accelerator.process_index
    world = accelerator.num_processes
    device = accelerator.device
    vae.eval()
    progress = tqdm(
        sample_ids[rank::world],
        desc=f"latent cache rank {rank}",
        disable=not accelerator.is_local_main_process,
    )
    for sample_id in progress:
        out_path = latent_dir / f"{sample_id}.pt"
        if out_path.exists():
            continue
        gt = _clip01(np.load(Path(args.gt_dir) / f"{sample_id}.npy").astype(np.float32))
        target = np.repeat(gt[..., None], 3, axis=2)
        tensor = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=weight_dtype)
        tensor = tensor * 2.0 - 1.0
        with torch.no_grad():
            posterior = vae.encode(tensor).latent_dist
            if hasattr(posterior, "mode"):
                latents = posterior.mode()
            else:
                latents = posterior.sample()
            latents = (latents * vae.config.scaling_factor).squeeze(0).detach().float().cpu()
        tmp_path = out_path.with_name(
            f"{out_path.stem}.{os.getpid()}.{random.randint(0, 1_000_000)}.tmp.pt"
        )
        torch.save(latents, tmp_path)
        tmp_path.replace(out_path)
    accelerator.wait_for_everyone()


def _compute_hard_weights(sample_ids: list[str], lr_dir: Path, scale: int, strength: float) -> list[float]:
    if strength <= 0.0:
        return [1.0 for _ in sample_ids]
    scores: list[float] = []
    for sample_id in tqdm(sample_ids, desc="hard-sample scores"):
        lr = _clip01(np.load(lr_dir / f"{sample_id}.npy").astype(np.float32))
        lr_up = _upsample(lr, scale=scale)
        scharr_x = cv2.Scharr(lr_up, cv2.CV_32F, 1, 0)
        scharr_y = cv2.Scharr(lr_up, cv2.CV_32F, 0, 1)
        grad_energy = float(np.mean(np.sqrt(scharr_x * scharr_x + scharr_y * scharr_y)))
        lap_energy = float(np.mean(np.abs(cv2.Laplacian(lr_up, cv2.CV_32F, ksize=3))))
        mean = cv2.blur(lr_up, (7, 7))
        sq_mean = cv2.blur(lr_up * lr_up, (7, 7))
        var_energy = float(np.mean(np.maximum(sq_mean - mean * mean, 0.0)))
        orientation = float(np.std(np.arctan2(scharr_y, scharr_x + 1e-8)))
        scores.append(grad_energy + lap_energy + 4.0 * var_energy + 0.1 * orientation)
    arr = np.asarray(scores, dtype=np.float64)
    arr = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-12)
    weights = 1.0 + float(strength) * arr
    return weights.astype(np.float64).tolist()


def _composite_val_score(metrics: dict[str, float], primary: str) -> float:
    value = metrics.get(primary)
    if value is None or math.isnan(value):
        return metrics["val_loss"]
    if primary in {"val_psnr", "val_ssim"}:
        return -float(value)
    return float(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SD1.5 ControlNet/T2I Adapter on paired train data.")
    parser.add_argument("--backend", choices=["controlnet", "adapter"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--val-lr-dir", default="", help="Optional validation LR dir. Defaults to --lr-dir.")
    parser.add_argument("--val-gt-dir", default="", help="Optional validation GT dir. Defaults to --gt-dir.")
    parser.add_argument("--train-split-file", default="data/splits/fold0.json")
    parser.add_argument("--train-split-section", default="train_ids")
    parser.add_argument("--val-split-file", default="data/splits/fold0.json")
    parser.add_argument("--val-split-section", default="val_ids")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=128)
    parser.add_argument("--base-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--control-model", default="lllyasviel/control_v11p_sd15_canny")
    parser.add_argument("--adapter-model", default="TencentARC/t2iadapter_canny_sd15v2")
    parser.add_argument("--cache-dir")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--median-size", type=int, default=3)
    parser.add_argument("--canny-low", type=int, default=80)
    parser.add_argument("--canny-high", type=int, default=180)
    parser.add_argument("--conditioning-mode", choices=["edge", "hybrid_vst"], default="edge")
    parser.add_argument("--vst-checkpoint", default="")
    parser.add_argument("--condition-stack", choices=["edge", "hybrid"], default="hybrid")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--best-metric", choices=["val_loss", "val_latent_l1", "val_psnr", "val_ssim"], default="val_loss")
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--unet-lora", action="store_true")
    parser.add_argument("--unet-lora-rank", type=int, default=8)
    parser.add_argument("--unet-lora-alpha", type=float, default=8.0)
    parser.add_argument("--unet-lora-lr", type=float, default=1e-5)
    parser.add_argument("--unet-lora-targets", default="to_q,to_k,to_v,to_out.0")
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="fp16")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--snr-gamma", type=float, default=0.0)
    parser.add_argument("--x0-latent-loss-weight", type=float, default=0.0)
    parser.add_argument("--decoded-image-loss-weight", type=float, default=0.0)
    parser.add_argument("--min-timestep", type=int, default=0)
    parser.add_argument("--max-timestep", type=int, default=999)
    parser.add_argument("--low-timestep-prob", type=float, default=0.0)
    parser.add_argument("--low-timestep-max", type=int, default=250)
    parser.add_argument("--metric-val-batches", type=int, default=4)
    parser.add_argument("--eval-fixed-timestep", type=int, default=-1)
    parser.add_argument("--cache-conditions", action="store_true")
    parser.add_argument("--condition-cache-dir", default="outputs/cache/diffusion_conditions")
    parser.add_argument("--cache-latents", action="store_true")
    parser.add_argument("--latent-cache-dir", default="outputs/cache/sd15_vae_latents")
    parser.add_argument("--hard-patch-mining", action="store_true")
    parser.add_argument("--hard-sampling-strength", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
    )
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    history_path = output_dir / "history.csv"
    manifest_path = output_dir / "run_manifest.json"

    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = vars(args).copy()
        manifest["world_size"] = accelerator.num_processes
        with manifest_path.open("w") as handle:
            json.dump(manifest, handle, indent=2)

    train_ids = _resolve_sample_ids(Path(args.train_split_file), args.train_split_section, args.max_train_samples)
    val_ids = _resolve_sample_ids(Path(args.val_split_file), args.val_split_section, args.max_val_samples)
    condition_cache_dir = Path(args.condition_cache_dir) if args.cache_conditions else None
    latent_cache_dir = Path(args.latent_cache_dir) if args.cache_latents else None
    val_lr_dir = Path(args.val_lr_dir) if args.val_lr_dir else Path(args.lr_dir)
    val_gt_dir = Path(args.val_gt_dir) if args.val_gt_dir else Path(args.gt_dir)

    train_dataset = PairedDiffusionDataset(
        sample_ids=train_ids,
        lr_dir=Path(args.lr_dir),
        gt_dir=Path(args.gt_dir),
        backend=args.backend,
        scale=args.scale,
        median_size=args.median_size,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        conditioning_mode=args.conditioning_mode,
        vst_checkpoint=args.vst_checkpoint,
        condition_stack=args.condition_stack,
        condition_cache_dir=condition_cache_dir,
        latent_cache_dir=latent_cache_dir,
    )
    val_dataset = PairedDiffusionDataset(
        sample_ids=val_ids,
        lr_dir=val_lr_dir,
        gt_dir=val_gt_dir,
        backend=args.backend,
        scale=args.scale,
        median_size=args.median_size,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        conditioning_mode=args.conditioning_mode,
        vst_checkpoint=args.vst_checkpoint,
        condition_stack=args.condition_stack,
        condition_cache_dir=condition_cache_dir,
        latent_cache_dir=latent_cache_dir,
    )

    _, pipe, trainable_model, noise_scheduler, unet, vae = _build_components(args)
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder

    del pipe

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    vae.eval()
    text_encoder.eval()
    unet.eval()

    if args.unet_lora:
        targets = tuple(item.strip() for item in args.unet_lora_targets.split(",") if item.strip())
        replaced = _apply_unet_lora(unet, rank=args.unet_lora_rank, alpha=args.unet_lora_alpha, target_suffixes=targets)
        if replaced <= 0:
            raise RuntimeError(f"No UNet LoRA target modules matched suffixes: {targets}")
        accelerator.print(f"enabled UNet LoRA rank={args.unet_lora_rank} alpha={args.unet_lora_alpha} modules={replaced}")

    if args.gradient_checkpointing and hasattr(trainable_model, "enable_gradient_checkpointing"):
        trainable_model.enable_gradient_checkpointing()
    if args.gradient_checkpointing and args.unet_lora and hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()

    param_groups: list[dict[str, Any]] = [
        {
            "params": [param for param in trainable_model.parameters() if param.requires_grad],
            "lr": args.learning_rate,
            "weight_decay": args.weight_decay,
        }
    ]
    if args.unet_lora:
        lora_params = _lora_parameters(unet)
        if not lora_params:
            raise RuntimeError("UNet LoRA was requested but no LoRA parameters were created")
        param_groups.append({"params": lora_params, "lr": args.unet_lora_lr, "weight_decay": args.weight_decay})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    if accelerator.is_main_process and args.cache_conditions:
        _precompute_condition_cache(train_dataset, "cache train conditions", args.num_workers)
        _precompute_condition_cache(val_dataset, "cache val conditions", max(1, args.num_workers // 2))
    accelerator.wait_for_everyone()

    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    else:
        weight_dtype = torch.float32

    device = accelerator.device
    vae.to(device=device, dtype=weight_dtype)
    text_encoder.to(device=device, dtype=weight_dtype)
    unet.to(device=device, dtype=weight_dtype)
    if args.unet_lora:
        _keep_lora_trainable_fp32(unet)

    _precompute_latent_cache(
        accelerator=accelerator,
        args=args,
        sample_ids=sorted(set(train_ids + val_ids)),
        vae=vae,
        weight_dtype=weight_dtype,
    )

    sampler = None
    shuffle = True
    if args.hard_patch_mining:
        weights = _compute_hard_weights(train_ids, Path(args.lr_dir), args.scale, args.hard_sampling_strength)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=shuffle,
        sampler=sampler,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
        persistent_workers=args.num_workers > 1,
        collate_fn=_collate,
    )

    total_update_steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_training_steps = max(1, args.epochs * total_update_steps_per_epoch)
    warmup_steps = min(args.warmup_steps, max(1, total_training_steps - 1))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_training_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if args.unet_lora:
        trainable_model, unet, optimizer, train_loader, val_loader = accelerator.prepare(
            trainable_model,
            unet,
            optimizer,
            train_loader,
            val_loader,
        )
    else:
        trainable_model, optimizer, train_loader, val_loader = accelerator.prepare(
            trainable_model,
            optimizer,
            train_loader,
            val_loader,
        )

    tokenized = tokenizer(
        [args.prompt],
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids.to(device)
    max_batch_for_tokens = max(args.train_batch_size, args.eval_batch_size) * args.gradient_accumulation_steps * max(1, accelerator.num_processes)
    input_ids = tokenized.expand(max_batch_for_tokens, -1).contiguous()

    history: list[dict[str, float]] = []
    best_score = float("inf")
    bad_epochs = 0
    global_step = 0
    train_param_refs = [param for group in optimizer.param_groups for param in group["params"]]

    accelerator.print(
        f"backend={args.backend} world_size={accelerator.num_processes} train={len(train_dataset)} "
        f"val={len(val_dataset)} batch={args.train_batch_size} epochs={args.epochs} "
        f"best_metric={args.best_metric} early_stop={args.early_stopping_patience}"
    )

    for epoch in range(1, args.epochs + 1):
        trainable_model.train()
        if args.unet_lora:
            unet.train()
        else:
            unet.eval()
        running_loss = 0.0
        steps = 0
        progress = tqdm(train_loader, disable=not accelerator.is_local_main_process, desc=f"epoch {epoch:02d} train")
        for batch in progress:
            accum_models = (trainable_model, unet) if args.unet_lora else (trainable_model,)
            with accelerator.accumulate(*accum_models):
                with accelerator.autocast():
                    out = _forward_and_loss(
                        args=args,
                        batch=batch,
                        trainable_model=trainable_model,
                        unet=unet,
                        vae=vae,
                        text_encoder=text_encoder,
                        input_ids=input_ids,
                        noise_scheduler=noise_scheduler,
                        weight_dtype=weight_dtype,
                    )
                    loss = out.loss

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(train_param_refs, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.detach().item())
            steps += 1
            if accelerator.sync_gradients:
                global_step += 1
            progress.set_postfix(loss=f"{running_loss / max(1, steps):.4f}", lr=f"{lr_scheduler.get_last_lr()[0]:.2e}")

        train_loss = running_loss / max(1, steps)
        val_metrics = _evaluate(
            accelerator=accelerator,
            args=args,
            dataloader=val_loader,
            trainable_model=trainable_model,
            unet=unet,
            vae=vae,
            text_encoder=text_encoder,
            input_ids=input_ids,
            noise_scheduler=noise_scheduler,
            weight_dtype=weight_dtype,
        )
        val_score = _composite_val_score(val_metrics, args.best_metric)

        row = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_metrics["val_loss"]),
            "val_latent_l1": float(val_metrics["val_latent_l1"]),
            "val_psnr": float(val_metrics["val_psnr"]),
            "val_ssim": float(val_metrics["val_ssim"]),
            "lr": float(lr_scheduler.get_last_lr()[0]),
        }
        history.append(row)

        if accelerator.is_main_process:
            _write_history(history_path, history)

        accelerator.wait_for_everyone()

        accelerator.print(
            f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_metrics['val_loss']:.6f} "
            f"val_psnr={val_metrics['val_psnr']:.3f} val_ssim={val_metrics['val_ssim']:.4f} "
            f"lr={lr_scheduler.get_last_lr()[0]:.6e}"
        )

        unwrapped = accelerator.unwrap_model(trainable_model)
        unwrapped_unet = accelerator.unwrap_model(unet) if args.unet_lora else unet
        if accelerator.is_main_process:
            last_dir = output_dir / "last"
            unwrapped.save_pretrained(last_dir, safe_serialization=True)
            if args.unet_lora:
                _save_unet_lora(
                    unwrapped_unet,
                    last_dir / "unet_lora.pt",
                    {
                        "rank": args.unet_lora_rank,
                        "alpha": args.unet_lora_alpha,
                        "targets": args.unet_lora_targets,
                    },
                )

            improved = val_score < (best_score - float(args.early_stopping_min_delta))
            if improved:
                best_score = val_score
                bad_epochs = 0
                best_dir = output_dir / "best"
                unwrapped.save_pretrained(best_dir, safe_serialization=True)
                if args.unet_lora:
                    _save_unet_lora(
                        unwrapped_unet,
                        best_dir / "unet_lora.pt",
                        {
                            "rank": args.unet_lora_rank,
                            "alpha": args.unet_lora_alpha,
                            "targets": args.unet_lora_targets,
                        },
                    )
                with (output_dir / "best_metric.json").open("w") as handle:
                    json.dump({"epoch": epoch, "best_metric": args.best_metric, "score": val_score, **val_metrics}, handle, indent=2)
            else:
                bad_epochs += 1
                if args.early_stopping_patience > 0 and bad_epochs >= args.early_stopping_patience:
                    with (output_dir / "early_stop.json").open("w") as handle:
                        json.dump(
                            {
                                "stopped_epoch": epoch,
                                "patience": args.early_stopping_patience,
                                "best_metric": args.best_metric,
                                "best_score": best_score,
                            },
                            handle,
                            indent=2,
                        )
        accelerator.wait_for_everyone()
        stop_tensor = torch.tensor(
            int(args.early_stopping_patience > 0 and bad_epochs >= args.early_stopping_patience),
            device=accelerator.device,
        )
        if accelerator.num_processes > 1:
            stop_tensor = accelerator.reduce(stop_tensor, reduction="max")
        if int(stop_tensor.item()) > 0:
            accelerator.print(f"early stopping at epoch={epoch} patience={args.early_stopping_patience}")
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
