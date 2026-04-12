#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kla_restore.data import RestorationTrainDataset, load_split_file
from kla_restore.inference import load_models, normalize_weights, predict_ensemble
from kla_restore.metrics import compute_batch_metrics


def _checkpoints_from_summary(path: str | None, top_n: int) -> list[str]:
    if path is None:
        return []
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    rows = rows[:top_n] if top_n > 0 else rows
    return [row["checkpoint"] for row in rows if Path(row["checkpoint"]).exists()]


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        key = str(Path(item))
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _load_val_loader(args: argparse.Namespace) -> DataLoader:
    split = load_split_file(args.split_file)
    dataset = RestorationTrainDataset(
        gt_dir=args.gt_dir,
        lr_dir=args.lr_dir,
        sample_ids=list(split["val_ids"]),
        patch_size_hr=0,
        scale=2,
        augment=False,
        synthetic_prob=0.0,
        lr_aug_prob=0.0,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available() and not args.cpu,
    )


def _predict_all(checkpoint: str, loader: DataLoader, device: torch.device, use_tta: bool) -> tuple[np.ndarray, np.ndarray]:
    models, _ = load_models([checkpoint], device=device)
    preds = []
    targets = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=Path(checkpoint).parent.name, leave=False):
            lr = batch["lr"].to(device, non_blocking=True)
            pred = predict_ensemble(models, [1.0], lr, use_tta=use_tta).clamp(0.0, 1.0)
            preds.append(pred.cpu().numpy()[:, 0].astype(np.float32))
            targets.append(batch["gt"].numpy()[:, 0].astype(np.float32))
    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(preds, axis=0), np.concatenate(targets, axis=0)


def _score(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    return compute_batch_metrics(np.clip(preds, 0.0, 1.0), targets)


def _score_psnr_only(preds: np.ndarray, targets: np.ndarray) -> float:
    clipped = np.clip(preds, 0.0, 1.0)
    mse = np.mean((clipped - targets) ** 2, axis=(1, 2))
    mse = np.maximum(mse, 1e-12)
    return float(np.mean(10.0 * np.log10(1.0 / mse)))


def _average(pred_bank: np.ndarray, indices: list[int], weights: list[float]) -> np.ndarray:
    weights_np = np.asarray(normalize_weights(weights, len(indices)), dtype=np.float32)
    return np.tensordot(weights_np, pred_bank[indices], axes=(0, 0)).astype(np.float32)


def _greedy_search(pred_bank: np.ndarray, targets: np.ndarray, names: list[str], max_models: int) -> dict[str, object]:
    single_scores = []
    for idx, name in enumerate(names):
        metrics = _score(pred_bank[idx], targets)
        single_scores.append({"indices": [idx], "weights": [1.0], "name": name, **metrics})

    best_single = max(single_scores, key=lambda item: float(item["psnr"]))
    current_indices = list(best_single["indices"])
    current_weights = list(best_single["weights"])
    current_score = {"psnr": float(best_single["psnr"]), "ssim": float(best_single["ssim"])}
    history = [{"step": 1, "indices": current_indices, "weights": current_weights, **current_score}]

    alpha_grid = np.linspace(0.05, 0.95, 19, dtype=np.float32)
    while len(current_indices) < min(max_models, len(names)):
        best_candidate = None
        unused = [idx for idx in range(len(names)) if idx not in current_indices]
        current_pred = _average(pred_bank, current_indices, current_weights)
        for idx in unused:
            candidate_pred = pred_bank[idx]
            for alpha in alpha_grid:
                mixed = (1.0 - float(alpha)) * current_pred + float(alpha) * candidate_pred
                psnr = _score_psnr_only(mixed, targets)
                candidate = {
                    "idx": idx,
                    "alpha": float(alpha),
                    "psnr": psnr,
                }
                if best_candidate is None or candidate["psnr"] > best_candidate["psnr"]:
                    best_candidate = candidate
        if best_candidate is None or best_candidate["psnr"] <= current_score["psnr"] + 1e-5:
            break

        alpha = float(best_candidate["alpha"])
        current_weights = [weight * (1.0 - alpha) for weight in current_weights] + [alpha]
        current_indices.append(int(best_candidate["idx"]))
        current_weights = normalize_weights(current_weights, len(current_weights))
        selected_pred = _average(pred_bank, current_indices, current_weights)
        full_metrics = _score(selected_pred, targets)
        current_score = {"psnr": float(full_metrics["psnr"]), "ssim": float(full_metrics["ssim"])}
        history.append(
            {
                "step": len(current_indices),
                "indices": list(current_indices),
                "weights": list(current_weights),
                **current_score,
            }
        )

    return {
        "single_scores": single_scores,
        "history": history,
        "indices": current_indices,
        "weights": current_weights,
        **current_score,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Search validation-optimal checkpoint ensembles.")
    parser.add_argument("--summary-csv")
    parser.add_argument("--top-n", type=int, default=6)
    parser.add_argument("--checkpoint", action="append", default=[], help="Extra checkpoint path. Can be repeated.")
    parser.add_argument("--gt-dir", default="data/raw/train/train/GT")
    parser.add_argument("--lr-dir", default="data/raw/train/train/NoisyLR")
    parser.add_argument("--split-file", default="data/splits/fold0.json")
    parser.add_argument("--output-json", default="outputs/reports/ensemble_best.json")
    parser.add_argument("--output-csv", default="outputs/reports/ensemble_search.csv")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-models", type=int, default=4)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    checkpoints = _dedupe(_checkpoints_from_summary(args.summary_csv, args.top_n) + list(args.checkpoint))
    if not checkpoints:
        raise SystemExit("No checkpoints found for ensemble search")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    loader = _load_val_loader(args)
    names = [Path(checkpoint).parent.name for checkpoint in checkpoints]

    pred_arrays = []
    targets = None
    for checkpoint in checkpoints:
        preds, batch_targets = _predict_all(checkpoint, loader, device, use_tta=args.tta)
        pred_arrays.append(preds)
        targets = batch_targets if targets is None else targets

    pred_bank = np.stack(pred_arrays, axis=0)
    assert targets is not None

    result = _greedy_search(pred_bank, targets, names=names, max_models=args.max_models)
    selected = [checkpoints[idx] for idx in result["indices"]]

    output_payload = {
        "checkpoints": selected,
        "weights": result["weights"],
        "val_psnr": result["psnr"],
        "val_ssim": result["ssim"],
        "all_checkpoints": checkpoints,
        "history": result["history"],
        "single_scores": result["single_scores"],
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(output_payload, indent=2))

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["kind", "step", "models", "weights", "psnr", "ssim"])
        writer.writeheader()
        for item in result["single_scores"]:
            writer.writerow(
                {
                    "kind": "single",
                    "step": 1,
                    "models": names[item["indices"][0]],
                    "weights": "1.000000",
                    "psnr": f"{float(item['psnr']):.6f}",
                    "ssim": f"{float(item['ssim']):.6f}",
                }
            )
        for item in result["history"]:
            writer.writerow(
                {
                    "kind": "greedy",
                    "step": item["step"],
                    "models": "|".join(names[idx] for idx in item["indices"]),
                    "weights": "|".join(f"{weight:.6f}" for weight in item["weights"]),
                    "psnr": f"{float(item['psnr']):.6f}",
                    "ssim": f"{float(item['ssim']):.6f}",
                }
            )

    print(f"selected {len(selected)} models")
    for checkpoint, weight in zip(selected, result["weights"]):
        print(f"{weight:.6f} {checkpoint}")
    print(f"val_psnr={float(result['psnr']):.4f} val_ssim={float(result['ssim']):.4f}")
    print(f"wrote {output_json}")
    print(f"wrote {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
