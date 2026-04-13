import base64
import os
import zipfile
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
    "/kaggle/input/kla-precomputed-ensemble-best-public",
    "/kaggle/input/kla-precomputed-ensemble-best-public/submission",
    "/kaggle/input/kla-precomputed-ensemble-best/submission",
    "/kaggle/input/kla-precomputed-ensemble-best",
]


def find_existing_dir(candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError(f"None of the candidate directories exist: {candidates}")


def find_test_dir() -> Path:
    try:
        return find_existing_dir(TEST_DIR_CANDIDATES)
    except FileNotFoundError:
        input_root = Path("/kaggle/input")
        if not input_root.exists():
            raise
        matches = sorted(
            path for path in input_root.rglob("NoisyLR")
            if path.is_dir() and any(child.suffix == ".npy" for child in path.iterdir())
        )
        if matches:
            return matches[0]
        raise


def write_submission_csv(submission_dir: Path, output_csv: Path) -> None:
    rows = []
    files = sorted([f for f in os.listdir(submission_dir) if f.endswith(".npy")])
    for idx, file in enumerate(files, start=1):
        arr = np.load(submission_dir / file)
        buffer = BytesIO()
        np.save(buffer, arr.astype(np.float32))
        rows.append({"id": idx, "npy_base64": base64.b64encode(buffer.getvalue()).decode()})
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def materialize_predictions(pred_root: Path, work_dir: Path) -> Path:
    npy_files = sorted(pred_root.glob("*.npy"))
    if npy_files:
        return pred_root

    zip_files = sorted(pred_root.glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError(f"No .npy or .zip prediction assets found in {pred_root}")

    extract_dir = work_dir / "predictions_unzipped"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_files[0]) as archive:
        archive.extractall(extract_dir)

    nested_submission = extract_dir / "submission"
    if nested_submission.exists():
        return nested_submission
    return extract_dir


def find_prediction_root() -> Path:
    return find_existing_dir(PREDICTION_DIR_CANDIDATES)


def main():
    input_dir = find_test_dir()
    output_dir = Path("/kaggle/working/submission")
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = materialize_predictions(find_prediction_root(), Path("/kaggle/working"))

    input_files = sorted(path.name for path in input_dir.glob("*.npy"))
    if not input_files:
        raise RuntimeError(f"No test files found in {input_dir}")
    pred_files = sorted(path.name for path in pred_dir.glob("*.npy"))
    if len(pred_files) != len(input_files):
        raise RuntimeError(
            f"Prediction count mismatch: found {len(pred_files)} files in {pred_dir}, expected {len(input_files)}"
        )

    print(f"test dir: {input_dir}")
    print(f"prediction dir: {pred_dir}")
    print(f"prediction files: {len(pred_files)}")

    for file_name in input_files:
        src = pred_dir / file_name
        if not src.exists():
            raise FileNotFoundError(f"Missing prediction {src}")
        arr = np.load(src).astype(np.float32)
        if arr.shape != (256, 256):
            raise ValueError(f"{file_name} has shape {arr.shape}, expected (256, 256)")
        if not np.isfinite(arr).all():
            raise ValueError(f"{file_name} contains NaN/Inf")
        np.save(output_dir / file_name, arr)

    write_submission_csv(output_dir, Path("/kaggle/working/submission.csv"))
    print("submission created with", len(input_files), "rows")


if __name__ == "__main__":
    main()
