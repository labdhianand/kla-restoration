# Recent Restoration Architecture Zoo

This zoo targets the competition-specific problem: grayscale mixed-degradation restoration with fixed `2x` super-resolution.

The implementations are competition-scale adaptations of recent architecture ideas, not vendor-copy BasicSR repos. Every model uses the same trainer, split, losses, and inference path so leaderboard differences are attributable to architecture and augmentation behavior rather than framework drift.

## Architectures

- `hat_sr`: HAT-style hybrid attention using window attention, channel attention, and overlapping local convolution.
- `srformer_sr`: SRFormer-style permuted self-attention with large-window attention and channel/spatial permutation.
- `dat_sr`: DAT-style dual aggregation with alternating spatial window attention and channel self-attention.
- `grl_sr`: GRL-style global/regional/local modeling through stripe convolution, window attention, and channel attention.
- `fftformer_sr`: FFTFormer-style frequency-domain attention solver plus gated frequency-aware FFN.
- `promptir_sr`: PromptIR-style degradation-conditioned prompt modulation.
- `adair_sr`: AdaIR-style low/high frequency mining and adaptive modulation.
- `mambair_sr`: MambaIR-style restoration block with local recurrence and channel interaction.
- `mambairv2_sr`: MambaIRv2-style attentive state-space restoration combining scan mixing and attention.
- `atd_sr`: ATD-style adaptive token dictionary attention plus local-window refinement.

`abair_sr` remains in the model registry as a backup adaptive-adapter experiment, but it is not part of the default proceedings-backed 10-model slate.

## Smoke Test

```bash
python scripts/smoke_arch_zoo.py
```

## Train All Candidates

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_arch_zoo.py \
  --epochs 12 \
  --embed-dim 40 \
  --depth 4 \
  --batch-size 12 \
  --val-batch-size 12
```

## Export A Winning Checkpoint

```bash
python scripts/export_torchscript.py \
  --checkpoint outputs/checkpoints/arch_zoo/hat_sr_zoo/best.pt \
  --output outputs/kaggle_model/model.pt
```

Upload `outputs/kaggle_model/model.pt` to Kaggle as a dataset attached to the kernel. The Kaggle script first tries to load this TorchScript model, so it works for every architecture in the zoo.

## Source Papers Used

- HAT: [Hybrid Attention Transformer for Image Restoration](https://arxiv.org/abs/2309.05239), arXiv 2023.
- SRFormer: [Permuted Self-Attention for Single Image Super-Resolution](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhou_SRFormer_Permuted_Self-Attention_for_Single_Image_Super-Resolution_ICCV_2023_paper.pdf), ICCV 2023.
- DAT: [Dual Aggregation Transformer for Image Super-Resolution](https://openaccess.thecvf.com/content/ICCV2023/papers/Chen_Dual_Aggregation_Transformer_for_Image_Super-Resolution_ICCV_2023_paper.pdf), ICCV 2023.
- GRL: [Efficient and Explicit Modelling of Image Hierarchies for Image Restoration](https://openaccess.thecvf.com/content/CVPR2023/html/Li_Efficient_and_Explicit_Modelling_of_Image_Hierarchies_for_Image_Restoration_CVPR_2023_paper.html), CVPR 2023.
- FFTFormer: [Efficient Frequency Domain-based Transformers for High-Quality Image Deblurring](https://openaccess.thecvf.com/content/CVPR2023/html/Kong_Efficient_Frequency_Domain-Based_Transformers_for_High-Quality_Image_Deblurring_CVPR_2023_paper.html), CVPR 2023.
- PromptIR: [Prompting for All-in-One Blind Image Restoration](https://arxiv.org/abs/2306.13090), NeurIPS 2023.
- MambaIR: [A Simple Baseline for Image Restoration with State-Space Model](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02740.pdf), ECCV 2024.
- MambaIRv2: [Attentive State Space Restoration](https://arxiv.org/abs/2411.15269), arXiv 2024/CVPR 2025.
- AdaIR: [Adaptive All-in-One Image Restoration via Frequency Mining and Modulation](https://arxiv.org/abs/2403.14614), arXiv 2024/ICLR 2025.
- ATD: [Transcending the Limit of Local Window: Advanced Super-Resolution Transformer with Adaptive Token Dictionary](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_Transcending_the_Limit_of_Local_Window_Advanced_Super-Resolution_Transformer_with_CVPR_2024_paper.pdf), CVPR 2024.
