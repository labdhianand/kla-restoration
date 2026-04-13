#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TRANSFORMERS_NO_TF=1

python scripts/finetune_diffusion_conditioner.py \
  --backend controlnet \
  --control-model outputs/diffusion_checkpoints/controlnet_sd15_hybrid_vst_ft_local/best \
  --output-dir outputs/diffusion_checkpoints/controlnet_sd15_hybrid_vst_full_augplus_lora_local \
  --lr-dir data/realesrgan/full_holdout128_augplus/train/NoisyLR \
  --gt-dir data/realesrgan/full_holdout128_augplus/train/GT \
  --val-lr-dir data/realesrgan/full_holdout128_augplus/val/NoisyLR \
  --val-gt-dir data/realesrgan/full_holdout128_augplus/val/GT \
  --train-split-file data/splits/full_holdout128_augplus_diffusion.json \
  --train-split-section train_ids \
  --val-split-file data/splits/full_holdout128_augplus_diffusion.json \
  --val-split-section val_ids \
  --conditioning-mode hybrid_vst \
  --vst-checkpoint outputs/noise2vst/noise2vst_global.pt \
  --condition-stack hybrid \
  --epochs 100 \
  --early-stopping-patience 10 \
  --early-stopping-min-delta 0.001 \
  --best-metric val_psnr \
  --train-batch-size 2 \
  --eval-batch-size 2 \
  --gradient-accumulation-steps 4 \
  --learning-rate 1.5e-6 \
  --unet-lora \
  --unet-lora-rank 8 \
  --unet-lora-alpha 8 \
  --unet-lora-lr 5e-6 \
  --weight-decay 1e-2 \
  --warmup-steps 300 \
  --num-workers 12 \
  --max-val-samples 128 \
  --mixed-precision fp16 \
  --gradient-checkpointing \
  --snr-gamma 5.0 \
  --x0-latent-loss-weight 0.25 \
  --decoded-image-loss-weight 0.02 \
  --min-timestep 0 \
  --max-timestep 850 \
  --low-timestep-prob 0.75 \
  --low-timestep-max 300 \
  --eval-fixed-timestep 120 \
  --metric-val-batches 16 \
  --cache-conditions \
  --cache-latents \
  --hard-patch-mining \
  --hard-sampling-strength 4.0
