#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.training import train_from_config
from kla_restore.utils import load_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a restoration model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--init-checkpoint", default="")
    args = parser.parse_args()

    config = load_yaml(args.config)
    if args.resume:
        config.setdefault("training", {})["resume_checkpoint"] = args.resume
    if args.init_checkpoint:
        config.setdefault("training", {})["init_checkpoint"] = args.init_checkpoint
    train_from_config(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
