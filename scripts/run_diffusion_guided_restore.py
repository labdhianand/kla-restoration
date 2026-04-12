#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy.ndimage import median_filter
from tqdm.auto import tqdm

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

        def __getattr__(self, _name: str):
            return lambda *args, **kwargs: None

    torch.xpu = _TorchXPUShim()  # type: ignore[attr-defined]

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusers import (
    ControlNetModel,
    StableDiffusionAdapterPipeline,
    StableDiffusionControlNetImg2ImgPipeline,
    T2IAdapter,
    UniPCMultistepScheduler,
)

from kla_restore.metrics import compute_psnr, compute_ssim
from kla_restore.noise2vst import HybridVSTPreprocessor


DEFAULT_PROMPT = (
    "clean grayscale scientific image, denoised, sharp edges, faithful structure, "
    "high detail, artifact-free, monochrome"
)
DEFAULT_NEGATIVE_PROMPT = (
    "color, painting, illustration, cartoon, watermark, text, oversmoothed, duplicate, "
    "distorted geometry, extra objects, low detail, blur"
)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.lora_down = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base.out_features, bias=False)
        self.base.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        down_weight = self.lora_down.weight.to(device=x.device, dtype=x.dtype)
        up_weight = self.lora_up.weight.to(device=x.device, dtype=x.dtype)
        lora = F.linear(x, down_weight)
        lora = F.linear(lora, up_weight)
        return self.base(x) + lora * self.scale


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


def _load_unet_lora(unet: nn.Module, lora_path: str | Path) -> None:
    payload = torch.load(lora_path, map_location="cpu")
    metadata = payload.get("metadata", {})
    rank = int(metadata.get("rank", 8))
    alpha = float(metadata.get("alpha", rank))
    targets = tuple(str(metadata.get("targets", "to_q,to_k,to_v,to_out.0")).split(","))
    replaced = _apply_unet_lora(unet, rank=rank, alpha=alpha, target_suffixes=tuple(item.strip() for item in targets if item.strip()))
    if replaced <= 0:
        raise RuntimeError(f"No UNet LoRA target modules matched while loading {lora_path}")
    missing, unexpected = unet.load_state_dict(payload["state_dict"], strict=False)
    unexpected = [item for item in unexpected if "lora_" in item]
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys while loading {lora_path}: {unexpected}")


def _load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def _resolve_sample_ids(args: argparse.Namespace) -> list[str]:
    if args.ids:
        return [item.strip() for item in args.ids.split(",") if item.strip()]
    if args.split_file and args.split_section:
        payload = _load_json(Path(args.split_file))
        values = payload.get(args.split_section)
        if not isinstance(values, list):
            raise ValueError(f"Split section '{args.split_section}' missing from {args.split_file}")
        sample_ids = [str(item) for item in values]
        if args.max_samples > 0:
            sample_ids = sample_ids[: args.max_samples]
        return sample_ids

    lr_dir = Path(args.lr_dir)
    sample_ids = sorted(path.stem for path in lr_dir.glob("*.npy"))
    if args.max_samples > 0:
        sample_ids = sample_ids[: args.max_samples]
    return sample_ids


def _clip01(image: np.ndarray) -> np.ndarray:
    return np.clip(image.astype(np.float32), 0.0, 1.0)


def _upsample(image: np.ndarray, scale: int) -> np.ndarray:
    h, w = image.shape
    return cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC).astype(np.float32)


def _to_rgb_pil(image: np.ndarray) -> Image.Image:
    image_u8 = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(image_u8, mode="L").convert("RGB")


def _to_gray_np(image: Image.Image) -> np.ndarray:
    gray = ImageOps.grayscale(image)
    return np.asarray(gray, dtype=np.float32) / 255.0


def _make_edge_map(image: np.ndarray, median_size: int, canny_low: int, canny_high: int) -> tuple[np.ndarray, np.ndarray]:
    filtered = median_filter(image, size=median_size, mode="nearest").astype(np.float32)
    image_u8 = (np.clip(filtered, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    edges = cv2.Canny(image_u8, threshold1=canny_low, threshold2=canny_high)
    edge_rgb = np.repeat(edges[..., None], 3, axis=2)
    return filtered, edge_rgb


def _save_preview(
    preview_path: Path,
    lr_up: np.ndarray,
    median_img: np.ndarray,
    edge_rgb: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray | None,
) -> None:
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    tiles = [
        Image.fromarray((np.clip(lr_up, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L").convert("RGB"),
        Image.fromarray((np.clip(median_img, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L").convert("RGB"),
        Image.fromarray(edge_rgb, mode="RGB"),
        Image.fromarray((np.clip(pred, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L").convert("RGB"),
    ]
    if gt is not None:
        tiles.append(Image.fromarray((np.clip(gt, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L").convert("RGB"))

    width = sum(tile.width for tile in tiles)
    height = max(tile.height for tile in tiles)
    canvas = Image.new("RGB", (width, height), color=(0, 0, 0))
    offset = 0
    for tile in tiles:
        canvas.paste(tile, (offset, 0))
        offset += tile.width
    canvas.save(preview_path)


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
        except Exception as exc:  # pragma: no cover - runtime fallback
            errors.append(f"{extra or {'default': True}} -> {exc}")
    joined = "\n".join(errors)
    raise RuntimeError(f"Unable to load model '{model_id}'. Attempts:\n{joined}")


def _build_pipeline(args: argparse.Namespace, device: torch.device) -> tuple[str, Any]:
    dtype = torch.float16 if device.type == "cuda" and not args.force_fp32 else torch.float32
    if args.backend == "controlnet":
        controlnet = _from_pretrained_with_fallback(
            ControlNetModel,
            args.control_model,
            torch_dtype=dtype,
            cache_dir=args.cache_dir,
        )
        pipe = _from_pretrained_with_fallback(
            StableDiffusionControlNetImg2ImgPipeline,
            args.base_model,
            controlnet=controlnet,
            torch_dtype=dtype,
            cache_dir=args.cache_dir,
            safety_checker=None,
            requires_safety_checker=False,
        )
    else:
        adapter = _from_pretrained_with_fallback(
            T2IAdapter,
            args.adapter_model,
            torch_dtype=dtype,
            cache_dir=args.cache_dir,
        )
        pipe = _from_pretrained_with_fallback(
            StableDiffusionAdapterPipeline,
            args.base_model,
            adapter=adapter,
            torch_dtype=dtype,
            cache_dir=args.cache_dir,
            safety_checker=None,
            requires_safety_checker=False,
        )

    if args.unet_lora:
        _load_unet_lora(pipe.unet, args.unet_lora)

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=not args.show_pipeline_progress)
    pipe.to(device)
    pipe.enable_attention_slicing()
    return str(dtype), pipe


def _run_controlnet(
    pipe: StableDiffusionControlNetImg2ImgPipeline,
    init_image: Image.Image,
    control_image: Image.Image,
    args: argparse.Namespace,
    generator: torch.Generator,
) -> Image.Image:
    output = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=init_image,
        control_image=control_image,
        strength=args.strength,
        guidance_scale=args.guidance_scale,
        controlnet_conditioning_scale=args.control_scale,
        num_inference_steps=args.steps,
        generator=generator,
    )
    return output.images[0]


def _run_adapter(
    pipe: StableDiffusionAdapterPipeline,
    control_image: Image.Image,
    width: int,
    height: int,
    args: argparse.Namespace,
    generator: torch.Generator,
) -> Image.Image:
    output = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=control_image,
        width=width,
        height=height,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.steps,
        generator=generator,
    )
    return output.images[0]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="One-off diffusion experiment: median filter -> edge extraction -> SD1.5 ControlNet/T2I-Adapter restore."
    )
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--split-section", default="val_ids")
    parser.add_argument("--ids", help="Comma-separated sample ids. Overrides --split-file/--split-section.")
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--output-dir", default="outputs/diffusion_experiments/sd15_edge_guided")
    parser.add_argument("--backend", choices=["controlnet", "adapter"], default="controlnet")
    parser.add_argument("--base-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--control-model", default="lllyasviel/control_v11p_sd15_canny")
    parser.add_argument("--adapter-model", default="TencentARC/t2iadapter_canny_sd15v2")
    parser.add_argument("--unet-lora", default="", help="Optional UNet LoRA checkpoint saved by finetune_diffusion_conditioner.py.")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--median-size", type=int, default=3)
    parser.add_argument("--canny-low", type=int, default=80)
    parser.add_argument("--canny-high", type=int, default=180)
    parser.add_argument("--conditioning-mode", choices=["edge", "hybrid_vst"], default="edge")
    parser.add_argument("--vst-checkpoint", default="")
    parser.add_argument("--condition-stack", choices=["edge", "hybrid"], default="hybrid")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--control-scale", type=float, default=1.25)
    parser.add_argument("--blend-input", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--force-fp32", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--show-pipeline-progress", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "predictions"
    preview_dir = output_dir / "previews"
    pred_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    sample_ids = _resolve_sample_ids(args)
    if not sample_ids:
        raise ValueError("No samples selected for diffusion experiment")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    dtype_name, pipe = _build_pipeline(args, device)

    run_manifest = {
        "backend": args.backend,
        "base_model": args.base_model,
        "control_model": args.control_model if args.backend == "controlnet" else None,
        "adapter_model": args.adapter_model if args.backend == "adapter" else None,
        "dtype": dtype_name,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "steps": args.steps,
        "strength": args.strength,
        "guidance_scale": args.guidance_scale,
        "control_scale": args.control_scale,
        "median_size": args.median_size,
        "canny_low": args.canny_low,
        "canny_high": args.canny_high,
        "conditioning_mode": args.conditioning_mode,
        "vst_checkpoint": args.vst_checkpoint,
        "condition_stack": args.condition_stack,
        "blend_input": args.blend_input,
        "seed": args.seed,
        "sample_ids": sample_ids,
    }
    with (output_dir / "run_manifest.json").open("w") as handle:
        json.dump(run_manifest, handle, indent=2)

    rows: list[dict[str, Any]] = []
    lr_dir = Path(args.lr_dir)
    gt_dir = Path(args.gt_dir)
    vst_preprocessor = None
    if args.conditioning_mode == "hybrid_vst":
        if not args.vst_checkpoint:
            raise ValueError("--vst-checkpoint is required for --conditioning-mode hybrid_vst")
        vst_preprocessor = HybridVSTPreprocessor.from_checkpoint(
            args.vst_checkpoint,
            device="cpu" if device.type == "cpu" else device,
        )

    with torch.inference_mode():
        progress = tqdm(sample_ids, desc="diffusion restore")
        for offset, sample_id in enumerate(progress):
            lr = np.load(lr_dir / f"{sample_id}.npy").astype(np.float32)
            lr = _clip01(lr)
            lr_up = _upsample(lr, scale=args.scale)
            if args.conditioning_mode == "hybrid_vst":
                assert vst_preprocessor is not None
                vst_result = vst_preprocessor.process(lr_up, canny_low=args.canny_low, canny_high=args.canny_high)
                median_img = vst_result.stabilized
                edge_rgb = vst_result.edge_rgb
                if args.condition_stack == "hybrid":
                    condition_rgb = (np.clip(vst_result.condition_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
                else:
                    condition_rgb = edge_rgb
            else:
                median_img, edge_rgb = _make_edge_map(
                    lr_up,
                    median_size=args.median_size,
                    canny_low=args.canny_low,
                    canny_high=args.canny_high,
                )
                condition_rgb = edge_rgb
            init_pil = _to_rgb_pil(median_img)
            control_pil = Image.fromarray(condition_rgb, mode="RGB")
            control_pil_gray = Image.fromarray(edge_rgb[..., 0], mode="L")
            generator = torch.Generator(device=device.type).manual_seed(args.seed + offset)

            if args.backend == "controlnet":
                output_image = _run_controlnet(pipe, init_pil, control_pil, args, generator)
            else:
                output_image = _run_adapter(pipe, control_pil_gray, init_pil.width, init_pil.height, args, generator)

            pred = _to_gray_np(output_image)
            pred = (1.0 - args.blend_input) * pred + args.blend_input * lr_up
            pred = np.clip(pred.astype(np.float32), 0.0, 1.0)

            gt_path = gt_dir / f"{sample_id}.npy"
            gt = np.load(gt_path).astype(np.float32) if gt_path.exists() else None
            gt = _clip01(gt) if gt is not None else None

            np.save(pred_dir / f"{sample_id}.npy", pred.astype(np.float32))
            _save_preview(preview_dir / f"{sample_id}.png", lr_up, median_img, edge_rgb, pred, gt)

            row: dict[str, Any] = {
                "id": sample_id,
                "prediction_path": str(pred_dir / f"{sample_id}.npy"),
                "preview_path": str(preview_dir / f"{sample_id}.png"),
            }
            if gt is not None:
                row["psnr"] = compute_psnr(pred, gt)
                row["ssim"] = compute_ssim(pred, gt)
                progress.set_postfix(psnr=f"{row['psnr']:.3f}", ssim=f"{row['ssim']:.4f}")
            rows.append(row)

    csv_path = output_dir / "metrics.csv"
    fieldnames = ["id", "psnr", "ssim", "prediction_path", "preview_path"]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    metric_rows = [row for row in rows if "psnr" in row]
    if metric_rows:
        mean_psnr = float(np.mean([float(row["psnr"]) for row in metric_rows]))
        mean_ssim = float(np.mean([float(row["ssim"]) for row in metric_rows]))
        summary = {
            "samples": len(rows),
            "mean_psnr": mean_psnr,
            "mean_ssim": mean_ssim,
            "metrics_csv": str(csv_path),
            "predictions_dir": str(pred_dir),
            "previews_dir": str(preview_dir),
        }
    else:
        summary = {
            "samples": len(rows),
            "metrics_csv": str(csv_path),
            "predictions_dir": str(pred_dir),
            "previews_dir": str(preview_dir),
        }

    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
