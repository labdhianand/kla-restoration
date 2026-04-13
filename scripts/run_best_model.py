#!/usr/bin/env python3

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "upstream" / "nafssr_t_x2_fold0_fast.yml"
INFER_SCRIPT = ROOT / "scripts" / "run_upstream_basicsr_inference.py"
DEFAULT_INPUT_DIR = ROOT / "data" / "upstream" / "fold0" / "val" / "NoisyLR"
DEFAULT_GT_DIR = ROOT / "data" / "upstream" / "fold0" / "val" / "GT"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "upstream_eval" / "nafssr_t_x2_fold0_val_wrapper"
CHECKPOINT_CANDIDATES = [
    ROOT / "third_party" / "NAFNet" / "experiments" / "kla_nafssr_t_x2_fold0_fast" / "models" / "net_g_5000.pth",
    ROOT / "third_party" / "NAFNet" / "experiments" / "kla_nafssr_t_x2_fold0_fast" / "models" / "net_g_latest.pth",
]


def _resolve_checkpoint(explicit: str) -> Path:
    if explicit:
        checkpoint = Path(explicit).resolve()
        if checkpoint.is_file():
            return checkpoint
        raise SystemExit(f"Missing checkpoint: {checkpoint}")
    for candidate in CHECKPOINT_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "No default NAFSSR-T checkpoint found. Pass --checkpoint explicitly or train it with scripts/train_best_model.py."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the best trusted single model for this repo: upstream NAFSSR-T x2."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--gt-dir", default=str(DEFAULT_GT_DIR), help="Pass an empty string to skip evaluation.")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--write-submission-csv", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the delegated command without executing it.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        raise SystemExit(f"Missing config: {config_path}")
    if not INFER_SCRIPT.is_file():
        raise SystemExit(f"Missing inference script: {INFER_SCRIPT}")

    checkpoint = _resolve_checkpoint(args.checkpoint)
    cmd = [
        sys.executable,
        str(INFER_SCRIPT),
        "--config",
        str(config_path),
        "--checkpoint",
        str(checkpoint),
        "--input-dir",
        str(Path(args.input_dir).resolve()),
        "--output-dir",
        str(Path(args.output_dir).resolve()),
    ]
    if args.gt_dir:
        cmd.extend(["--gt-dir", str(Path(args.gt_dir).resolve())])
    if args.tta:
        cmd.append("--tta")
    if args.cpu:
        cmd.append("--cpu")
    if args.write_submission_csv:
        cmd.append("--write-submission-csv")

    print("Launching:", shlex.join(cmd))
    if args.dry_run:
        return 0

    subprocess.run(cmd, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
