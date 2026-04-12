#!/usr/bin/env bash
set -euo pipefail

cd /data/saksham/kla

export PYTHONPATH=/data/saksham/kla/sitepkgs:.
export HF_HOME=/data/saksham/kla/.hf-cache
export HUGGINGFACE_HUB_CACHE=/data/saksham/kla/.hf-cache
export TRANSFORMERS_NO_TF=1
export TOKENIZERS_PARALLELISM=false
PY=/data/krishn/miniconda3/bin/python
LOGDIR=outputs/logs
OUT=outputs/diffusion_checkpoints/controlnet_sd15_hybrid_vst_ft_saksham

mkdir -p "$LOGDIR" "$OUT"

CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 "$PY" \
  scripts/finetune_diffusion_conditioner.py \
  --backend controlnet \
  --output-dir "$OUT" \
  --cache-dir /data/saksham/kla/.hf-cache \
  --local-files-only \
  --conditioning-mode hybrid_vst \
  --vst-checkpoint outputs/noise2vst/noise2vst_global.pt \
  --condition-stack hybrid \
  --epochs 8 \
  --train-batch-size 4 \
  --eval-batch-size 4 \
  --learning-rate 8e-6 \
  --warmup-steps 120 \
  --num-workers 6 \
  --max-val-samples 128 \
  --gradient-checkpointing \
  > "${LOGDIR}/controlnet_sd15_hybrid_vst_ft_saksham.log" 2>&1
