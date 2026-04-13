#!/usr/bin/env bash
set -euo pipefail

cd /data/saksham/kla

export PYTHONPATH=/data/saksham/kla/sitepkgs:.
export HF_HOME=/data/saksham/kla/.hf-cache
export HUGGINGFACE_HUB_CACHE=/data/saksham/kla/.hf-cache
export TRANSFORMERS_CACHE=/data/saksham/kla/.hf-cache
export TRANSFORMERS_NO_TF=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,7}"

PYTHON=/data/krishn/miniconda3/bin/python
GPUS="${GPUS:-2}"
BASE="${BASE:-outputs/diffusion_checkpoints/controlnet_sd15_hybrid_vst_strong_stage_a_saksham_gpu2/best}"
OUT="${OUT:-outputs/diffusion_checkpoints/controlnet_sd15_hybrid_vst_full_augplus_lora_saksham}"

mkdir -p outputs/logs outputs/cache/diffusion_conditions outputs/cache/sd15_vae_latents "$OUT"

COMMON_ARGS=(
  scripts/finetune_diffusion_conditioner.py \
  --backend controlnet \
  --control-model "${BASE}" \
  --output-dir "${OUT}" \
  --lr-dir data/realesrgan/full_holdout128_augplus/train/NoisyLR \
  --gt-dir data/realesrgan/full_holdout128_augplus/train/GT \
  --val-lr-dir data/realesrgan/full_holdout128_augplus/val/NoisyLR \
  --val-gt-dir data/realesrgan/full_holdout128_augplus/val/GT \
  --train-split-file data/splits/full_holdout128_augplus_diffusion.json \
  --train-split-section train_ids \
  --val-split-file data/splits/full_holdout128_augplus_diffusion.json \
  --val-split-section val_ids \
  --cache-dir /data/saksham/kla/.hf-cache \
  --local-files-only \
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
)

if [ "${GPUS}" = "1" ]; then
  "${PYTHON}" "${COMMON_ARGS[@]}"
else
  "${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${GPUS}" "${COMMON_ARGS[@]}"
fi
