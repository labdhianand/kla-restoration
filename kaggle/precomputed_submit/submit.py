import base64
import os
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


TEST_DIR_CANDIDATES = [
    "/kaggle/input/competition-data/test/NoisyLR",
    "/kaggle/input/kla-ai-hack-x-iit-h-2026/test/NoisyLR",
    "/kaggle/input/kla-ai-hack-x-iit-h-2026/Test_NoisyLR/NoisyLR",
]

PREDICTION_DIR_CANDIDATES = [
    "/kaggle/input/kla-precomputed-ensemble-best/submission",
    "/kaggle/input/kla-precomputed-ensemble-best",
    "/kaggle/input/kla-precomputed-hybrid-sd15/submission",
    "/kaggle/input/kla-precomputed-hybrid-sd15",
]


def find_existing_dir(candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError(f"None of the candidate directories exist: {candidates}")


def write_submission_csv(submission_dir: Path, output_csv: Path) -> None:
    rows = []
    files = sorted([f for f in os.listdir(submission_dir) if f.endswith(".npy")])
    for idx, file in enumerate(files, start=1):
        arr = np.load(submission_dir / file)
        if arr.shape != (256, 256):
            raise ValueError(f"{file} has shape {arr.shape}, expected (256, 256)")
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"{file} contains NaN/Inf values")
        buffer = BytesIO()
        np.save(buffer, arr)
        rows.append({"id": idx, "npy_base64": base64.b64encode(buffer.getvalue()).decode()})
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print("submission created with", len(rows), "rows")


def main():
    input_dir = find_existing_dir(TEST_DIR_CANDIDATES)
    pred_dir = find_existing_dir(PREDICTION_DIR_CANDIDATES)
    output_dir = Path("/kaggle/working/submission")
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = sorted(path.name for path in input_dir.glob("*.npy"))
    if not input_files:
        raise RuntimeError(f"No test .npy files found in {input_dir}")

    for file_name in input_files:
        src = pred_dir / file_name
        if not src.exists():
            raise FileNotFoundError(f"Missing precomputed prediction: {src}")
        arr = np.load(src).astype(np.float32)
        if arr.shape != (256, 256):
            raise ValueError(f"{src} has shape {arr.shape}, expected (256, 256)")
        np.save(output_dir / file_name, arr)

    write_submission_csv(output_dir, Path("/kaggle/working/submission.csv"))
    print("test dir:", input_dir)
    print("prediction dir:", pred_dir)
    print("output dir:", output_dir)


if __name__ == "__main__":
    main()
