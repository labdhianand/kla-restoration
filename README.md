# Supervised Structured Image Restoration

This project trains a supervised-only grayscale restoration model for structured images with repetitive bands and ornamental textures.

Default model:
- `NAFNetRestorer`

Fallback model:
- `MPRNetRestorer`

Default analytic feature set:
- `x_raw`
- `guided_base`
- `guided_residual`
- `scharr_magnitude`
- `dog`
- `local_var`

Optional:
- `dwt_lh`

## Folder Layout

Expected paired layout:

```text
data/
  train/
    lr/
    gt/
  val/
    lr/
    gt/
```

The current repo also includes a local dataset at:

```text
data/raw/train/train/NoisyLR
data/raw/train/train/GT
```

## Install

```bash
python -m pip install torch torchvision pyyaml tqdm pillow opencv-python pywavelets tensorboard
```

## Train

Default paired same-size restoration:

```bash
python train.py --config configs/default.yaml
```

Current local x2 restoration dataset in this repo:

```bash
python train.py --config configs/local_nafnet_a4.yaml
```

Best trusted single-model path:

```bash
python scripts/train_best_model.py
```

Resume:

```bash
python train.py --config configs/local_nafnet_a4.yaml --resume outputs/nafnet_local_a4/last.pth
```

## Validate

```bash
python validate.py --config configs/local_nafnet_a4.yaml --checkpoint outputs/nafnet_local_a4/best_psnr.pth
```

Best trusted single-model evaluation:

```bash
python scripts/run_best_model.py --tta
```

## Inference

Single image:

```bash
python infer.py --config configs/local_nafnet_a4.yaml --checkpoint outputs/nafnet_local_a4/best_psnr.pth --input data/raw/Test_NoisyLR/NoisyLR/000000.npy --output-dir outputs/infer_example
```

Folder:

```bash
python infer.py --config configs/local_nafnet_a4.yaml --checkpoint outputs/nafnet_local_a4/best_psnr.pth --input data/raw/Test_NoisyLR/NoisyLR --output-dir outputs/infer_test
```

Folder with x8 self-ensemble and saved feature maps:

```bash
python infer.py --config configs/local_nafnet_a4.yaml --checkpoint outputs/nafnet_local_a4/best_psnr.pth --input data/raw/Test_NoisyLR/NoisyLR --output-dir outputs/infer_test_x8 --x8 --save-features
```

Tracked experiment summaries currently favor upstream `NAFSSR-T x2` as the strongest single model in this repo's fold-0 evaluation (`28.1406` PSNR / `0.7524` SSIM in `outputs/reports/model_best_worst_manifest.json`). The wrapper below runs that path with the stored upstream checkpoint by default:

```bash
python scripts/run_best_model.py \
  --input-dir data/raw/Test_NoisyLR/NoisyLR \
  --gt-dir '' \
  --output-dir outputs/submissions/upstream_nafssr_t_test \
  --write-submission-csv
```

## Offline Feature Cache

```bash
python features/precompute.py --lr-dir data/train/lr --gt-dir data/train/gt --output-dir outputs/feature_cache_precomputed
```

## Ablations

Run the requested presets:

```bash
python train.py --config configs/ablations/a0_raw.yaml
python train.py --config configs/ablations/a1_guided.yaml
python train.py --config configs/ablations/a2_scharr.yaml
python train.py --config configs/ablations/a3_dog.yaml
python train.py --config configs/ablations/a4_localvar.yaml
python train.py --config configs/ablations/a5_dwt.yaml
```

Feature presets:
- `A0`: `x_raw` only
- `A1`: `x_raw + guided_base + guided_residual`
- `A2`: `A1 + scharr_magnitude`
- `A3`: `A2 + dog`
- `A4`: `A3 + local_var`
- `A5`: `A4 + dwt_lh`

In this implementation the ablation is controlled by `features.ablation`.

## Outputs

Training writes:
- `history.csv`
- TensorBoard logs in `tb/`
- `last.pth`
- `best_psnr.pth`
- `best_ssim.pth`
- validation image strips in `val_images/`

## Notes

- Images are robustly normalized with `p0.5` and `p99.5`.
- The analytic filter parameters scale with image size.
- Training uses AdamW, cosine decay, AMP, gradient clipping, EMA, checkpointing, and validation logging.
- Inference pads to the configured network multiple and crops back to the original size.
