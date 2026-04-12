#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import (
    FILTER_BANK_GROUPS,
    _is_signed_filter,
    compute_filter_bank_np,
    estimate_poisson_gaussian_params_np,
    resolve_filter_bank_specs,
)


def _load_image(args: argparse.Namespace, sample_id: str, image_dir: str) -> np.ndarray:
    if args.image_path:
        path = Path(args.image_path)
    else:
        path = Path(image_dir) / f"{sample_id}.npy"
    return np.load(path).astype(np.float32)


def _panel_items(
    image: np.ndarray,
    filter_bank: list[str],
    gt: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray, str, float, float]]:
    gain, read_std = estimate_poisson_gaussian_params_np(image)
    items: list[tuple[str, np.ndarray, str, float, float]] = [("input", image, "gray", 0.0, 1.0)]
    if gt is not None:
        items.append(("ground_truth", gt, "gray", 0.0, 1.0))
    for spec, feature in compute_filter_bank_np(image, filter_bank, gain=gain, read_std=read_std):
        if _is_signed_filter(spec):
            items.append((spec, feature, "coolwarm", -1.0, 1.0))
        else:
            vmax = 1.0 if spec in {"gat", "median_3", "guided_5", "wiener_5"} or spec.startswith("local_") else 1.0
            items.append((spec, feature, "gray", 0.0, vmax))
    return items


def _plot(sample_id: str, items: list[tuple[str, np.ndarray, str, float, float]], output_path: Path) -> None:
    n_cols = 4
    n_rows = int(np.ceil(len(items) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 4.0 * n_rows), squeeze=False)
    fig.patch.set_facecolor("white")

    flat_axes = list(axes.ravel())
    for ax, (title, image, cmap, vmin, vmax) in zip(flat_axes, items):
        ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in flat_axes[len(items) :]:
        ax.axis("off")

    fig.suptitle(f"Filter ablation: {sample_id}", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render ordered filter-ablation panels for one or more images.")
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--image-path")
    parser.add_argument("--image-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--filter-bank", nargs="+", default=["requested_ablation"])
    parser.add_argument("--output-dir", default="outputs/plots/filter_ablation")
    parser.add_argument("--summary-json", default="outputs/reports/filter_ablation_summary.json")
    args = parser.parse_args()

    sample_ids = [str(item) for item in args.sample_id] or [Path(args.image_path).stem]
    filter_bank = resolve_filter_bank_specs(args.filter_bank)
    rows: list[dict[str, object]] = []
    for sample_id in sample_ids:
        image = np.clip(_load_image(args, sample_id, args.image_dir), 0.0, 1.0)
        gt_path = Path(args.gt_dir) / f"{sample_id}.npy"
        gt = np.clip(np.load(gt_path).astype(np.float32), 0.0, 1.0) if gt_path.exists() else None
        gain, read_std = estimate_poisson_gaussian_params_np(image)
        items = _panel_items(image, filter_bank, gt=gt)
        output_path = Path(args.output_dir) / f"{sample_id}.png"
        _plot(sample_id, items, output_path)
        rows.append(
            {
                "id": sample_id,
                "gain": gain,
                "read_std": read_std,
                "filters": ["input", *(["ground_truth"] if gt is not None else []), *filter_bank],
                "plot_path": str(output_path),
            }
        )

    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"groups": FILTER_BANK_GROUPS, "rows": rows}, indent=2))
    print(f"wrote {args.output_dir}")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
