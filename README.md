# Accelerating DeblurDiff: A Comparative Study of Inference-Time Acceleration Techniques

This repository contains our implementation and evaluation of four orthogonal,
**training-free** inference-time acceleration techniques applied to the
[DeblurDiff](https://arxiv.org/abs/2502.03810) real-world image-deblurring
framework. All variants reuse the original DeblurDiff checkpoint without any
modification to the trained weights — the changes are purely in the inference
pipeline.

## Variants

| Directory | Technique | What it changes |
|---|---|---|
| [DeblurDiff_orig/](DeblurDiff_orig/) | Baseline | Original DeblurDiff with 50-step DDIM sampling. |
| [DeblurDiff_StepTruncation/](DeblurDiff_StepTruncation/) | Sampling-Step Truncation | Reduces DDIM steps from 50 → 20 (~2.5× speedup). |
| [DeblurDiff_FP16/](DeblurDiff_FP16/) | FP16 Mixed Precision | Casts SD UNet, ControlNet, LKPN UNet, and time embeddings to FP16; keeps VAE, CLIP, and GroupNorm32 in FP32. |
| [DeblurDiff_DeepCache/](DeblurDiff_DeepCache/) | DeepCache | Caches deep UNet features and reuses them across consecutive timesteps; supports per-branch caching for CFG and tiled inference. |
| [DeblurDiff_A-FloPS/](DeblurDiff_A-FloPS/) | A-FloPS | Reinterprets the eps-prediction model as a flow-matching velocity field at inference time and integrates with a second-order adaptive exponential integrator. |

Each variant directory carries its own `README.md`, `changes.md`, training
script (`train.sh`), and inference script (`test.sh`).

## Repository Layout

```
Deblurdiff/
├── DeblurDiff_orig/             # baseline (50-step DDIM)
├── DeblurDiff_StepTruncation/   # 20-step DDIM
├── DeblurDiff_FP16/             # selective FP16 inference
├── DeblurDiff_DeepCache/        # cross-step feature reuse
├── DeblurDiff_A-FloPS/          # flow-matching sampler
├── metrics.py                   # generates comparison plots and tables
├── count_params.py              # reports per-variant checkpoint sizes
├── metric_comparison.png        # bar-chart comparison
├── metric_comparison_paper_style.png
├── metric_comparison_table.csv  # raw metric values
├── metric_comparison_table.png
└── report.tex                   # IEEE-format project report
```

## Setup

Each variant ships its own `environment.yml`. From the variant directory:

```bash
conda env create -f environment.yml
conda activate deblurdiff
```

The pretrained DeblurDiff checkpoint is available at the
[official release](https://drive.google.com/drive/folders/1CUtnUKbu_zTyjJ17F95UYyh2SDzCOHeW?usp=drive_link).
Place it inside the corresponding `checkpoint/` directory of each variant
(or symlink a single shared copy).

## Running Inference

Each variant has its own `test.sh`. Examples:

```bash
# Baseline
cd DeblurDiff_orig && bash test.sh

# DeepCache
cd DeblurDiff_DeepCache && bash test.sh
# (passes --deepcache --cache_interval 3 --cache_branch_id 0)

# A-FloPS
cd DeblurDiff_A-FloPS && bash test.sh
# (passes --sampler aflops --steps 10)
```

## Reproducing the Comparison

After running inference on every variant, regenerate the comparison plots and
tables from the root:

```bash
python metrics.py
```

This produces `metric_comparison.png`, `metric_comparison_paper_style.png`,
`metric_comparison_table.png`, and `metric_comparison_table.csv`.

## Results

Evaluated on the real-world deblurring test set at 512×512 resolution. Best
result per metric is **bold**.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | NIQE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ |
|---|---|---|---|---|---|---|---|
| DeblurDiff (baseline) | 23.7256 | 0.7141 | 0.2276 | 3.2040 | 62.3355 | 0.3642 | 0.4727 |
| FP16 | 23.7248 | 0.7142 | 0.2278 | 3.2082 | 62.3321 | 0.3647 | 0.4733 |
| DeepCache | 23.7338 | 0.7148 | 0.2259 | **3.1800** | **62.5827** | 0.3666 | 0.4749 |
| Sampling-Step Truncation | 24.0683 | 0.7288 | 0.2240 | 3.6734 | 60.9275 | 0.3783 | **0.4784** |
| A-FloPS | **24.3816** | **0.7392** | **0.2220** | 3.9817 | 52.5123 | 0.3064 | 0.3760 |

**Key findings:**
- **A-FloPS** achieves the highest fidelity to ground truth (PSNR / SSIM / LPIPS).
- **DeepCache** produces the strongest no-reference perceptual quality.
- **Sampling-Step Truncation** offers the best speed-quality trade-off (~2.5× faster, also improves fidelity).
- **FP16** matches the FP32 baseline within statistical noise while halving the precision footprint.

## Report

A full IEEE-format write-up of the methodology and results is provided at
[report.tex](report.tex). Compile with:

```bash
pdflatex report.tex
pdflatex report.tex   # second pass for cross-references
```

## Acknowledgments

This project builds on
[DeblurDiff](https://github.com/XPixelGroup/DiffBIR) (Wang et al., 2025),
[DeepCache](https://arxiv.org/abs/2312.00858) (Ma, Fang, and Wang, CVPR 2024),
and the A-FloPS sampling framework. We thank the original authors for
releasing their code.
