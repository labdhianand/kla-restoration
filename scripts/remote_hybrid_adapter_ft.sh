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
OUT=outputs/diffusion_checkpoints/adapter_sd15_hybrid_vst_ft_saksham

mkdir -p "$LOGDIR" "$OUT"

CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 "$PY" \
  scripts/finetune_diffusion_conditioner.py \
  --backend adapter \
  --output-dir "$OUT" \
  --cache-dir /data/saksham/kla/.hf-cache \
  --local-files-only \
  --conditioning-mode hybrid_vst \
  --vst-checkpoint outputs/noise2vst/noise2vst_global.pt \
  --condition-stack hybrid \
  --epochs 8 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 1.5e-5 \
  --warmup-steps 120 \
  --num-workers 6 \
  --max-val-samples 128 \
  > "${LOGDIR}/adapter_sd15_hybrid_vst_ft_saksham.log" 2>&1
