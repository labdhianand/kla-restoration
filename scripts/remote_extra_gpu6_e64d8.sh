#!/usr/bin/env bash
set -euo pipefail
cd /data/saksham/kla

export PYTHONPATH=/data/saksham/kla/sitepkgs:.
PY=/data/krishn/miniconda3/bin/python
OUT=outputs/checkpoints/arch_zoo_remote_extra_e64d8
LOGDIR=outputs/logs/remote_extra_e64d8

mkdir -p "$OUT" "$LOGDIR"
echo "$(date '+%F %T') start gpu=6 arch=mambairv2_sr seed=123"
rm -rf "${OUT}/mambairv2_sr_zoo"
CUDA_VISIBLE_DEVICES=6 PYTHONUNBUFFERED=1 "$PY" scripts/run_arch_zoo.py \
  --output-root "$OUT" \
  --epochs 18 \
  --embed-dim 64 \
  --depth 8 \
  --batch-size 14 \
  --val-batch-size 14 \
  --num-workers 6 \
  --synthetic-prob 0.35 \
  --lr-aug-prob 0.50 \
  --ssim 0.20 \
  --gradient 0.05 \
  --lr 0.0003 \
  --min-lr 0.000001 \
  --seed 123 \
  --architectures mambairv2_sr > "${LOGDIR}/mambairv2_sr.log" 2>&1
echo "$(date '+%F %T') done gpu=6 arch=mambairv2_sr seed=123"
