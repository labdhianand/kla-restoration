#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


def _normalize_weights(weights: list[float]) -> list[float]:
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    return [float(weight) / total for weight in weights]


def _write_submission_csv(submission_dir: Path, output_csv: Path) -> None:
    rows = []
    for idx, path in enumerate(sorted(submission_dir.glob("*.npy")), start=1):
        arr = np.load(path)
        buffer = BytesIO()
        np.save(buffer, arr.astype(np.float32))
        rows.append({"id": idx, "npy_base64": base64.b64encode(buffer.getvalue()).decode()})
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Blend multiple directories of .npy predictions into one submission.")
    parser.add_argument("--input-dir", action="append", required=True, help="Prediction directory. Repeat for each source.")
    parser.add_argument("--weights", nargs="+", type=float, required=True, help="Weights matching --input-dir order.")
    parser.add_argument("--output-dir", required=True, help="Directory for blended .npy files.")
    parser.add_argument("--write-submission-csv", action="store_true")
    args = parser.parse_args()

    input_dirs = [Path(item) for item in args.input_dir]
    if len(input_dirs) != len(args.weights):
        raise SystemExit(f"Expected {len(input_dirs)} weights, got {len(args.weights)}")
    weights = _normalize_weights(list(args.weights))

    file_sets = [sorted(path.name for path in root.glob("*.npy")) for root in input_dirs]
    reference = file_sets[0]
    for root, files in zip(input_dirs[1:], file_sets[1:]):
        if files != reference:
            raise SystemExit(f"Prediction files differ between {input_dirs[0]} and {root}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for file_name in reference:
        arrays = [np.load(root / file_name).astype(np.float32) for root in input_dirs]
        base_shape = arrays[0].shape
        if any(arr.shape != base_shape for arr in arrays[1:]):
            raise SystemExit(f"Shape mismatch for {file_name}")
        blended = np.zeros(base_shape, dtype=np.float32)
        for weight, arr in zip(weights, arrays):
            blended += float(weight) * arr
        np.save(output_dir / file_name, np.clip(blended, 0.0, 1.0).astype(np.float32))

    summary = {
        "input_dirs": [str(path) for path in input_dirs],
        "weights": weights,
        "samples": len(reference),
        "output_dir": str(output_dir),
    }
    if args.write_submission_csv:
        submission_csv = output_dir.parent / "submission.csv"
        _write_submission_csv(output_dir, submission_csv)
        summary["submission_csv"] = str(submission_csv)

    summary_path = output_dir.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
