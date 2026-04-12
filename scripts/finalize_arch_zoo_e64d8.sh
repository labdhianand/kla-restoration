#!/usr/bin/env bash
set -euo pipefail

SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/tmp/kla_known_hosts"
REMOTE="saksham@192.168.51.69"
REMOTE_ROOT="/data/saksham/kla"
LOCAL_ROOT="outputs/checkpoints/arch_zoo_e64d8"
REMOTE_LOCAL_ROOT="outputs/checkpoints/arch_zoo_remote_e64d8"
REMOTE_EXTRA_LOCAL_ROOT="outputs/checkpoints/arch_zoo_remote_extra_e64d8"
REPORT_DIR="outputs/reports"
PLOT_DIR="outputs/plots"
SUBMISSION_DIR="outputs/submissions"
LOG_DIR="outputs/logs"

mkdir -p "$REPORT_DIR" "$PLOT_DIR" "$SUBMISSION_DIR" "$LOG_DIR"

stamp() {
  date "+%F %T"
}

echo "$(stamp) waiting for local arch_zoo_e64d8 training"
while pgrep -f "scripts/run_arch_zoo.py --output-root ${LOCAL_ROOT} " >/dev/null; do
  sleep 60
done

echo "$(stamp) waiting for remote A40 jobs"
while ssh $SSH_OPTS "$REMOTE" "pgrep -f '^bash scripts/remote_a40_queue_e64d8.sh$' >/dev/null || pgrep -f '^bash scripts/remote_extra_gpu6_e64d8.sh$' >/dev/null"; do
  sleep 60
done

echo "$(stamp) syncing remote checkpoints"
rsync -a -e "ssh $SSH_OPTS" \
  "$REMOTE:$REMOTE_ROOT/outputs/checkpoints/arch_zoo_remote_e64d8/" \
  "$REMOTE_LOCAL_ROOT/"
rsync -a -e "ssh $SSH_OPTS" \
  "$REMOTE:$REMOTE_ROOT/outputs/checkpoints/arch_zoo_remote_extra_e64d8/" \
  "$REMOTE_EXTRA_LOCAL_ROOT/"

echo "$(stamp) summarizing single-model checkpoints"
python scripts/summarize_arch_zoo.py \
  --roots outputs/checkpoints/residual_sr_baseline "$LOCAL_ROOT" "$REMOTE_LOCAL_ROOT" "$REMOTE_EXTRA_LOCAL_ROOT" \
  --output-csv "$REPORT_DIR/arch_zoo_e64d8_summary.csv" \
  --best-file "$REPORT_DIR/arch_zoo_e64d8_best.txt"

best="$(cat "$REPORT_DIR/arch_zoo_e64d8_best.txt")"
echo "$(stamp) best single checkpoint: $best"

python scripts/plot_val_examples.py \
  --checkpoint "$best" \
  --output "$PLOT_DIR/arch_zoo_best_worst.png" \
  --scores-csv "$PLOT_DIR/arch_zoo_best_val_scores.csv" \
  --count 4 \
  --batch-size 16 \
  --num-workers 2

python scripts/make_submission.py \
  --checkpoint "$best" \
  --input-dir data/raw/Test_NoisyLR/NoisyLR \
  --output-dir "$SUBMISSION_DIR/arch_zoo_best/submission" \
  --batch-size 16 \
  --tta

echo "$(stamp) searching validation ensemble"
python scripts/search_ensemble.py \
  --summary-csv "$REPORT_DIR/arch_zoo_e64d8_summary.csv" \
  --top-n 6 \
  --output-json "$REPORT_DIR/ensemble_best.json" \
  --output-csv "$REPORT_DIR/ensemble_search.csv" \
  --batch-size 8 \
  --num-workers 2 \
  --max-models 4 \
  --tta

echo "$(stamp) building ensemble submission"
python scripts/make_ensemble_submission.py \
  --spec "$REPORT_DIR/ensemble_best.json" \
  --input-dir data/raw/Test_NoisyLR/NoisyLR \
  --output-dir "$SUBMISSION_DIR/ensemble_best/submission" \
  --batch-size 8 \
  --num-workers 2 \
  --tta

echo "$(stamp) finalization complete"
