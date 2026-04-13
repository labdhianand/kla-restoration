#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAFNET_ROOT = ROOT / "third_party" / "NAFNet"
TRAIN_SCRIPT = NAFNET_ROOT / "basicsr" / "train.py"
DEFAULT_CONFIG = ROOT / "configs" / "upstream" / "nafssr_t_x2_fold0_fast.yml"


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH", "")
    parts = [str(ROOT), str(NAFNET_ROOT)]
    if pythonpath:
        parts.append(pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train the best trusted single model for this repo: upstream NAFSSR-T x2 via BasicSR/NAFNet."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--launcher", choices=["none", "pytorch", "slurm"], default="none")
    parser.add_argument("--python", default=sys.executable, help="Python executable to use for the upstream launcher.")
    parser.add_argument("--dry-run", action="store_true", help="Print the launch command without executing it.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        raise SystemExit(f"Missing config: {config_path}")
    if not TRAIN_SCRIPT.is_file():
        raise SystemExit(f"Missing upstream train script: {TRAIN_SCRIPT}")

    cmd = [args.python, str(TRAIN_SCRIPT), "-opt", str(config_path), "--launcher", args.launcher]
    print("Launching:", shlex.join(cmd))
    if args.dry_run:
        return 0

    subprocess.run(cmd, cwd=NAFNET_ROOT, env=_build_env(), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
