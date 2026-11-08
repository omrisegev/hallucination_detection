# Bracha's LR trained on PRM800K, on GSP's inputs (R1) vs the Oct 28 inputs (R0)

Training: PRM800K, CROP's 8,000 answers minus the 823 problems shared with a test set; C by 5-fold CV grouped by problem. Applied unchanged. Every ranking uses the GAP count except GSP (its own count) and "p>.5" (the LR's own threshold). TPR/FPR: positive = a correct step (PRISM convention), in %.

## prmbench: official

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 66.37 | 64.47 | 64.67 | 59.39 |
| Oct 22 fusion + GAP | 70.40 | 71.09 | 69.51 | 66.25 |
| GSP | 71.44 | 72.58 | 69.94 | 67.88 |
| LR-R0 + GAP | 67.13 | 68.00 | 64.89 | 56.35 |
| LR-R1 + GAP | 68.20 | 69.52 | 64.34 | 56.51 |
| LR-R0 p>.5 | 64.69 | 66.72 | 63.35 | 54.91 |
| LR-R1 p>.5 | 68.53 | 69.30 | 65.29 | 56.66 |

## prmbench: within_auc

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 0.801 | 0.795 | 0.763 | 0.662 |
| Oct 22 fusion + GAP | 0.838 | 0.843 | 0.816 | 0.775 |
| GSP | 0.840 | 0.853 | 0.818 | 0.790 |
| LR-R0 + GAP | 0.791 | 0.806 | 0.757 | 0.615 |
| LR-R1 + GAP | 0.808 | 0.801 | 0.736 | 0.618 |
| LR-R0 p>.5 | 0.791 | 0.806 | 0.757 | 0.615 |
| LR-R1 p>.5 | 0.808 | 0.801 | 0.736 | 0.618 |

## prmbench: TPR

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 86.19 | 78.64 | 84.49 | 86.97 |
| Oct 22 fusion + GAP | 88.57 | 89.27 | 89.71 | 87.88 |
| GSP | 88.64 | 89.14 | 89.52 | 89.99 |
| LR-R0 + GAP | 85.26 | 84.90 | 86.92 | 83.38 |
| LR-R1 + GAP | 88.86 | 90.67 | 87.65 | 83.04 |
| LR-R0 p>.5 | 80.23 | 82.01 | 85.21 | 78.19 |
| LR-R1 p>.5 | 89.53 | 92.38 | 88.67 | 87.21 |

## prmbench: FPR

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 50.12 | 38.99 | 51.02 | 68.07 |
| Oct 22 fusion + GAP | 45.06 | 44.92 | 49.88 | 53.92 |
| GSP | 42.52 | 40.74 | 48.40 | 54.37 |
| LR-R0 + GAP | 46.13 | 42.95 | 55.31 | 69.53 |
| LR-R1 + GAP | 51.22 | 51.97 | 58.02 | 68.68 |
| LR-R0 p>.5 | 41.90 | 39.98 | 55.80 | 65.22 |
| LR-R1 p>.5 | 51.85 | 56.14 | 57.75 | 74.19 |

## socratic: official

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 69.49 | 68.16 | 69.99 | 50.38 |
| Oct 22 fusion + GAP | 66.89 | 57.43 | 64.99 | 57.06 |
| GSP | 72.49 | 67.25 | 66.52 | 53.87 |
| LR-R0 + GAP | 71.11 | 67.38 | 66.44 | 54.05 |
| LR-R1 + GAP | 70.59 | 69.49 | 64.99 | 55.13 |
| LR-R0 p>.5 | 71.22 | 66.81 | 63.00 | 52.94 |
| LR-R1 p>.5 | 70.31 | 67.14 | 59.49 | 52.49 |

## socratic: within_auc

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 0.824 | 0.814 | 0.796 | 0.549 |
| Oct 22 fusion + GAP | 0.776 | 0.613 | 0.698 | 0.590 |
| GSP | 0.826 | 0.812 | 0.733 | 0.596 |
| LR-R0 + GAP | 0.827 | 0.811 | 0.769 | 0.618 |
| LR-R1 + GAP | 0.829 | 0.803 | 0.757 | 0.608 |
| LR-R0 p>.5 | 0.827 | 0.811 | 0.769 | 0.618 |
| LR-R1 p>.5 | 0.829 | 0.803 | 0.757 | 0.608 |

## socratic: TPR

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 83.76 | 85.46 | 81.73 | 79.86 |
| Oct 22 fusion + GAP | 85.27 | 80.61 | 86.55 | 80.92 |
| GSP | 83.52 | 92.72 | 89.27 | 91.16 |
| LR-R0 + GAP | 84.69 | 85.94 | 83.20 | 77.52 |
| LR-R1 + GAP | 86.70 | 86.74 | 82.63 | 76.86 |
| LR-R0 p>.5 | 86.82 | 89.95 | 88.59 | 81.74 |
| LR-R1 p>.5 | 90.66 | 93.09 | 88.42 | 90.23 |

## socratic: FPR

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 46.00 | 50.68 | 42.41 | 77.24 |
| Oct 22 fusion + GAP | 52.97 | 65.85 | 57.93 | 66.81 |
| GSP | 39.34 | 60.22 | 57.96 | 79.83 |
| LR-R0 + GAP | 43.77 | 52.76 | 51.51 | 69.11 |
| LR-R1 + GAP | 47.30 | 49.54 | 53.74 | 66.57 |
| LR-R0 p>.5 | 46.17 | 58.14 | 63.51 | 74.50 |
| LR-R1 p>.5 | 52.48 | 60.79 | 69.24 | 81.16 |

## hard2verify: official

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 45.82 | 35.52 | 50.76 | 4.83 |
| Oct 22 fusion + GAP | 44.27 | 43.37 | 39.96 | 33.06 |
| GSP | 37.79 | 34.61 | 35.96 | 21.96 |
| LR-R0 + GAP | 49.88 | 40.08 | 48.30 | 42.30 |
| LR-R1 + GAP | 43.28 | 36.85 | 49.42 | 37.77 |
| LR-R0 p>.5 | 48.95 | 41.96 | 48.08 | 40.51 |
| LR-R1 p>.5 | 43.96 | 33.73 | 51.95 | 21.83 |

## hard2verify: within_auc

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 0.638 | 0.513 | 0.763 | 0.185 |
| Oct 22 fusion + GAP | 0.584 | 0.548 | 0.486 | 0.450 |
| GSP | 0.610 | 0.559 | 0.502 | 0.478 |
| LR-R0 + GAP | 0.736 | 0.584 | 0.749 | 0.620 |
| LR-R1 + GAP | 0.717 | 0.564 | 0.775 | 0.525 |
| LR-R0 p>.5 | 0.736 | 0.584 | 0.749 | 0.620 |
| LR-R1 p>.5 | 0.717 | 0.564 | 0.775 | 0.525 |

## hard2verify: TPR

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 81.18 | 79.80 | 80.59 | 82.94 |
| Oct 22 fusion + GAP | 77.16 | 75.29 | 76.18 | 78.53 |
| GSP | 86.76 | 85.88 | 82.55 | 12.65 |
| LR-R0 + GAP | 81.08 | 79.51 | 79.41 | 75.20 |
| LR-R1 + GAP | 82.94 | 82.55 | 82.45 | 76.86 |
| LR-R0 p>.5 | 83.04 | 81.47 | 82.25 | 75.59 |
| LR-R1 p>.5 | 86.86 | 89.31 | 83.14 | 88.92 |

## hard2verify: FPR

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| PRM alone + GAP | 68.08 | 77.16 | 62.96 | 97.51 |
| Oct 22 fusion + GAP | 68.96 | 69.55 | 72.91 | 79.06 |
| GSP | 75.84 | 78.33 | 77.01 | 16.84 |
| LR-R0 + GAP | 63.98 | 73.21 | 65.30 | 70.57 |
| LR-R1 + GAP | 70.72 | 76.28 | 64.71 | 74.96 |
| LR-R0 p>.5 | 65.30 | 71.74 | 66.03 | 72.33 |
| LR-R1 p>.5 | 70.57 | 79.21 | 62.23 | 87.55 |

## Training

| PRM | C R0 | CV AUROC R0 | C R1 | CV AUROC R1 | PRM share R0 | PRM share R1 (both PRM columns) |
|---|---|---|---|---|---|---|
| qwen_prm_7b | 10.0 | 0.8810 | 0.01 | 0.9234 | 0.046 | 0.320 |
| qwen_prm_72b | 10.0 | 0.8874 | 0.01 | 0.9491 | 0.029 | 0.298 |
| pure_prm | 0.01 | 0.8849 | 0.01 | 0.9075 | 0.298 | 0.301 |
| rlhflow_prm | 10.0 | 0.8316 | 0.1 | 0.9216 | 0.004 | 0.260 |
