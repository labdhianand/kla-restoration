#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _best_from_history(path: Path) -> dict[str, str] | None:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    return max(rows, key=lambda row: float(row["val_psnr"]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Rank trained architecture-zoo checkpoints by validation metrics.")
    parser.add_argument("--roots", nargs="+", required=True)
    parser.add_argument("--output-csv", default="outputs/reports/arch_zoo_summary.csv")
    parser.add_argument("--best-file", default="outputs/reports/arch_zoo_best.txt")
    args = parser.parse_args()

    rows = []
    for root in args.roots:
        root_path = Path(root)
        history_paths = list(root_path.glob("*/history.csv"))
        direct_history = root_path / "history.csv"
        if direct_history.exists():
            history_paths.append(direct_history)
        for history_path in history_paths:
            best = _best_from_history(history_path)
            if best is None:
                continue
            run_dir = history_path.parent
            checkpoint = run_dir / "best.pt"
            rows.append(
                {
                    "run": run_dir.name,
                    "root": str(Path(root)),
                    "checkpoint": str(checkpoint),
                    "best_epoch": best["epoch"],
                    "best_val_psnr": best["val_psnr"],
                    "best_val_ssim": best["val_ssim"],
                    "history": str(history_path),
                }
            )

    rows.sort(key=lambda row: float(row["best_val_psnr"]), reverse=True)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["rank", "run", "root", "checkpoint", "best_epoch", "best_val_psnr", "best_val_ssim", "history"],
        )
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({"rank": rank, **row})

    best_file = Path(args.best_file)
    best_file.parent.mkdir(parents=True, exist_ok=True)
    best_file.write_text(rows[0]["checkpoint"] + "\n" if rows else "")

    if rows:
        best = rows[0]
        print(
            f"best={best['run']} checkpoint={best['checkpoint']} "
            f"epoch={best['best_epoch']} psnr={float(best['best_val_psnr']):.4f} "
            f"ssim={float(best['best_val_ssim']):.4f}"
        )
    print(f"wrote {output_csv}")
    print(f"wrote {best_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
