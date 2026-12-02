# Multi-Model Evaluation & Comparison Report

- **Generated (UTC):** 2026-12-01 19:26:25 UTC
- **Protocol:** All models trained/fitted strictly on `train_normal`, thresholds calibrated strictly on `val_normal` (zero test leakage), and evaluated on the identical held-out MVTec AD `test` sets.

## 1. Per-Category Detailed Results

| Category | Model | Image AUROC | Precision | Recall | F1 | Pixel AUROC | AUPRO | Avg Inf (ms) | Load Time (s) | Ckpt (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bottle` | **PatchCore** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9854 | 0.9453 | 61.45 | 2.07 | 308.7 |
| `bottle` | **PaDiM** | 0.9976 | 1.0000 | 0.9365 | 0.9672 | 0.9776 | 0.9220 | 9.78 | 0.57 | 326.3 |
| `bottle` | **EfficientAD** | 1.0000 | 1.0000 | 0.9683 | 0.9839 | 0.9722 | 0.9006 | 57.71 | 0.09 | 30.8 |
| `screw` | **PatchCore** | 0.9522 | 0.9700 | 0.8151 | 0.8858 | 0.9829 | 0.9216 | 23.42 | 3.30 | 127.7 |
| `screw` | **PaDiM** | 0.7518 | 0.9333 | 0.2353 | 0.3758 | 0.9730 | 0.8932 | 9.05 | 0.58 | 326.3 |
| `screw` | **EfficientAD** | 0.8920 | 1.0000 | 0.3109 | 0.4744 | 0.9796 | 0.9394 | 68.64 | 0.13 | 30.8 |
| `metal_nut` | **PatchCore** | 0.9961 | 0.9892 | 0.9892 | 0.9892 | 0.9865 | 0.9406 | 62.28 | 2.17 | 319.5 |
| `metal_nut` | **PaDiM** | 0.9448 | 0.9710 | 0.7204 | 0.8272 | 0.9418 | 0.8553 | 8.81 | 0.66 | 326.3 |
| `metal_nut` | **EfficientAD** | 0.9604 | 0.9877 | 0.8602 | 0.9195 | 0.9216 | 0.7925 | 67.12 | 0.11 | 30.8 |

## 2. Macro-Average Performance Across Categories

| Model | Avg Image AUROC | Avg Precision | Avg Recall | Avg F1 | Avg Pixel AUROC | Avg AUPRO | Avg Inf (ms) | Avg Load (s) | Avg Ckpt (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PatchCore** | 0.9828 | 0.9864 | 0.9348 | 0.9583 | 0.9849 | 0.9358 | 49.05 | 2.51 | 252.0 |
| **PaDiM** | 0.8981 | 0.9681 | 0.6307 | 0.7234 | 0.9641 | 0.8902 | 9.22 | 0.60 | 326.3 |
| **EfficientAD** | 0.9508 | 0.9959 | 0.7131 | 0.7926 | 0.9578 | 0.8775 | 64.49 | 0.11 | 30.8 |

## 3. Generated Charts

- `reports/evaluation/image_auroc_comparison.png`
- `reports/evaluation/pixel_auroc_comparison.png`
- `reports/evaluation/aupro_comparison.png`
- `reports/evaluation/inference_speed_comparison.png`
