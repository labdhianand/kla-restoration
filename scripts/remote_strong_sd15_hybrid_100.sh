#!/usr/bin/env bash
set -euo pipefail

cd /data/saksham/kla

export PYTHONPATH=/data/saksham/kla/sitepkgs:.
export HF_HOME=/data/saksham/kla/.hf-cache
export TRANSFORMERS_CACHE=/data/saksham/kla/.hf-cache
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,7}"

PYTHON=/data/krishn/miniconda3/bin/python
GPUS="${GPUS:-2}"

STAGE_A=outputs/diffusion_checkpoints/controlnet_sd15_hybrid_vst_strong_stage_a_saksham
STAGE_B=outputs/diffusion_checkpoints/controlnet_sd15_hybrid_vst_strong_lora_stage_b_saksham

mkdir -p outputs/logs outputs/cache/diffusion_conditions outputs/cache/sd15_vae_latents

"${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${GPUS}" \
  scripts/finetune_diffusion_conditioner.py \
  --backend controlnet \
  --control-model outputs/diffusion_checkpoints/controlnet_sd15_hybrid_vst_ft_saksham/best \
  --output-dir "${STAGE_A}" \
  --conditioning-mode hybrid_vst \
  --vst-checkpoint outputs/noise2vst/noise2vst_global.pt \
  --condition-stack hybrid \
  --epochs 100 \
  --early-stopping-patience 10 \
  --early-stopping-min-delta 0.001 \
  --best-metric val_psnr \
  --train-batch-size 4 \
  --eval-batch-size 4 \
  --gradient-accumulation-steps 2 \
  --learning-rate 3e-6 \
  --weight-decay 1e-2 \
  --warmup-steps 300 \
  --num-workers 6 \
  --max-val-samples 128 \
  --mixed-precision fp16 \
  --gradient-checkpointing \
  --snr-gamma 5.0 \
  --x0-latent-loss-weight 0.20 \
  --decoded-image-loss-weight 0.02 \
  --min-timestep 0 \
  --max-timestep 850 \
  --low-timestep-prob 0.70 \
  --low-timestep-max 300 \
  --eval-fixed-timestep 120 \
  --metric-val-batches 16 \
  --cache-conditions \
  --cache-latents \
  --hard-patch-mining \
  --hard-sampling-strength 4.0 \
  --cache-dir /data/saksham/kla/.hf-cache \
  --local-files-only

"${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${GPUS}" \
  scripts/finetune_diffusion_conditioner.py \
  --backend controlnet \
  --control-model "${STAGE_A}/best" \
  --output-dir "${STAGE_B}" \
  --conditioning-mode hybrid_vst \
  --vst-checkpoint outputs/noise2vst/noise2vst_global.pt \
  --condition-stack hybrid \
  --epochs 100 \
  --early-stopping-patience 10 \
  --early-stopping-min-delta 0.001 \
  --best-metric val_psnr \
  --train-batch-size 2 \
  --eval-batch-size 4 \
  --gradient-accumulation-steps 4 \
  --learning-rate 1.5e-6 \
  --unet-lora \
  --unet-lora-rank 8 \
  --unet-lora-alpha 8 \
  --unet-lora-lr 5e-6 \
  --weight-decay 1e-2 \
  --warmup-steps 300 \
  --num-workers 6 \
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
  --hard-sampling-strength 4.0 \
  --cache-dir /data/saksham/kla/.hf-cache \
  --local-files-only
