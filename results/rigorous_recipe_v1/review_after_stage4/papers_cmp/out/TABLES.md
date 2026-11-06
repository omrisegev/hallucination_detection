# Our methods in the competitors' own metrics (computed 2026-11-06, scratch, development data)

Ours = computed here from stored scores (C10/C13 reproduce orientation_c10 C10_0 / group_gap_vote GV exactly; 440 parity checks, max diff 2.8e-14, out/PARITY.json). Published = copied from the paper as recorded in the repo; not reproduced; backbone, subset, threshold access differ as marked.

## 1. PRMBench overall + categories (PRMBench T3 / PRISM T7 / R-PRM T2 format)

| source | backbone / PRM | row | Overall | NR | NCL | Simplicity | ES | SC | DC | CI | Soundness | PS | DR | MS | Sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours | Qwen2.5-Math-PRM-7B | C10 | 71.47 | 70.65 | 72.63 | 71.64 | 73.63 | 72.35 | 71.50 | 77.42 | 73.73 | 65.85 | 69.35 | 90.12 | 75.11 |
| ours | Qwen2.5-Math-PRM-7B | C13 | 70.94 | 69.39 | 73.04 | 71.22 | 74.39 | 71.51 | 70.01 | 76.81 | 73.18 | 65.78 | 69.29 | 86.04 | 73.70 |
| ours | Qwen2.5-Math-PRM-7B | AUTO+GAP | 69.87 | 70.45 | 72.74 | 71.59 | 69.31 | 72.61 | 70.34 | 75.18 | 71.86 | 64.06 | 65.85 | 91.08 | 73.66 |
| ours | Qwen2.5-Math-PRM-7B | TELE16+GAP | 69.26 | 70.77 | 71.97 | 71.37 | 68.40 | 71.91 | 69.93 | 74.06 | 71.08 | 63.72 | 64.87 | 90.52 | 73.04 |
| ours | Qwen2.5-Math-PRM-7B | PRM native | 65.49 | 49.03 | 54.95 | 51.99 | 71.72 | 67.28 | 66.43 | 78.47 | 70.97 | 57.76 | 69.11 | 99.87 | 75.58 |
| ours | Qwen2.5-Math-PRM-7B | PRM+GAP | 68.01 | 55.21 | 63.07 | 59.14 | 73.11 | 70.08 | 68.17 | 79.29 | 72.66 | 63.38 | 70.63 | 94.64 | 76.22 |
| ours | Qwen2.5-Math-PRM-72B | C10 | 73.06 | 74.41 | 73.22 | 73.81 | 74.55 | 74.14 | 74.63 | 78.32 | 75.41 | 65.84 | 71.02 | 92.10 | 76.32 |
| ours | Qwen2.5-Math-PRM-72B | C13 | 71.39 | 72.13 | 73.87 | 73.00 | 72.94 | 71.82 | 72.29 | 75.90 | 73.24 | 65.40 | 69.25 | 86.99 | 73.88 |
| ours | Qwen2.5-Math-PRM-72B | AUTO+GAP | 70.18 | 73.32 | 72.62 | 72.97 | 69.66 | 72.77 | 70.85 | 74.69 | 71.99 | 64.20 | 65.97 | 88.26 | 72.81 |
| ours | Qwen2.5-Math-PRM-72B | TELE16+GAP | 69.68 | 71.78 | 72.35 | 72.07 | 69.01 | 71.57 | 71.23 | 74.02 | 71.46 | 64.31 | 65.83 | 87.95 | 72.70 |
| ours | Qwen2.5-Math-PRM-72B | PRM native | 68.18 | 50.45 | 58.67 | 54.56 | 73.66 | 71.07 | 72.15 | 78.52 | 73.85 | 60.26 | 71.16 | 99.44 | 76.95 |
| ours | Qwen2.5-Math-PRM-72B | PRM+GAP | 69.49 | 59.82 | 64.88 | 62.35 | 74.04 | 70.93 | 71.95 | 79.07 | 74.00 | 62.99 | 71.11 | 94.57 | 76.22 |
| ours | PURE-PRM-7B | C10 | 69.93 | 71.93 | 70.57 | 71.25 | 69.36 | 72.39 | 73.02 | 75.14 | 72.48 | 63.49 | 66.02 | 90.31 | 73.27 |
| ours | PURE-PRM-7B | C13 | 69.52 | 70.43 | 71.17 | 70.80 | 69.16 | 71.11 | 71.41 | 74.69 | 71.59 | 64.38 | 66.34 | 87.78 | 72.83 |
| ours | PURE-PRM-7B | AUTO+GAP | 69.06 | 72.48 | 70.79 | 71.63 | 66.38 | 72.85 | 71.48 | 74.72 | 71.36 | 63.43 | 62.89 | 90.66 | 72.32 |
| ours | PURE-PRM-7B | TELE16+GAP | 68.71 | 72.70 | 70.79 | 71.74 | 65.80 | 72.08 | 71.91 | 73.65 | 70.86 | 63.01 | 61.93 | 91.13 | 72.03 |
| ours | PURE-PRM-7B | PRM native | 65.31 | 49.14 | 55.14 | 52.14 | 71.13 | 68.90 | 63.98 | 76.87 | 70.22 | 60.27 | 69.27 | 97.93 | 75.82 |
| ours | PURE-PRM-7B | PRM+GAP | 66.24 | 53.45 | 60.36 | 56.91 | 71.41 | 68.87 | 64.26 | 77.53 | 70.52 | 62.33 | 69.49 | 94.49 | 75.44 |
| ours | RLHFlow-PRM-Mistral-8B | C10 | 67.20 | 68.37 | 67.05 | 67.71 | 65.56 | 70.46 | 71.74 | 70.74 | 69.62 | 62.33 | 62.01 | 95.11 | 73.15 |
| ours | RLHFlow-PRM-Mistral-8B | C13 | 65.70 | 64.24 | 69.64 | 66.94 | 65.48 | 66.67 | 68.71 | 67.53 | 67.10 | 62.33 | 62.12 | 88.78 | 71.08 |
| ours | RLHFlow-PRM-Mistral-8B | AUTO+GAP | 65.92 | 67.65 | 68.75 | 68.20 | 63.90 | 68.75 | 71.52 | 68.58 | 68.19 | 61.55 | 59.37 | 88.48 | 69.80 |
| ours | RLHFlow-PRM-Mistral-8B | TELE16+GAP | 66.17 | 68.49 | 68.97 | 68.73 | 64.31 | 69.58 | 70.57 | 68.36 | 68.20 | 61.69 | 59.76 | 89.28 | 70.25 |
| ours | RLHFlow-PRM-Mistral-8B | PRM native | 54.43 | 46.23 | 47.35 | 46.79 | 56.65 | 55.18 | 54.42 | 63.82 | 57.52 | 51.50 | 56.21 | 97.93 | 68.55 |
| ours | RLHFlow-PRM-Mistral-8B | PRM+GAP | 59.39 | 49.55 | 58.27 | 53.91 | 61.90 | 60.63 | 59.05 | 67.71 | 62.32 | 57.07 | 60.53 | 91.21 | 69.60 |
| published | Qwen2.5-Math-PRM-7B | Qwen2.5-Math-PRM-7B (paper baseline) | 65.50 | 49.10 | 55.00 | 52.10 | 71.70 | 67.40 | 66.30 | 78.50 | 71.00 | 57.70 | 69.10 | 99.70 | 75.50 |
| published | Qwen2.5-Math-PRM-7B re-trained | PRISM 132k Curriculum-4 | 68.00 | 53.50 | 66.00 | 59.70 | 73.80 | 67.50 | 67.10 | 75.60 | 71.00 | 62.40 | 70.10 | 98.70 | 77.10 |
| published | Qwen2.5-Math-PRM-7B re-trained | PRISM 132k Curriculum-3 | 68.00 | 52.30 | 63.70 | 58.00 | 73.90 | 68.50 | 67.40 | 77.40 | 71.80 | 61.10 | 70.60 | 99.30 | 77.00 |
| published | Qwen2.5-Math-7B-Instruct (new generative PRM) | R-PRM-7B-DPO | 66.80 | 52.20 | 58.20 | 55.20 | — | — | — | — | 71.20 | 61.20 | — | — | 76.60 |

## 2. PRISM Table 2 rates (positive = valid step)

| source | PRM | row | FPR | FNR | Precision | TPR | TNR | PRMScore | FPR @TPR 87.3 (labelled) | PRMScore @TPR 87.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| ours | Qwen2.5-Math-PRM-7B | C10 | 42.09 | 11.50 | 91.82 | 88.50 | 57.91 | 71.47 | 45.81 | 68.97 |
| ours | Qwen2.5-Math-PRM-7B | C13 | 38.19 | 13.67 | 92.35 | 86.33 | 61.81 | 70.94 | 46.18 | 68.82 |
| ours | Qwen2.5-Math-PRM-7B | AUTO+GAP | 47.02 | 11.17 | 90.98 | 88.83 | 52.98 | 69.87 | 49.68 | 67.46 |
| ours | Qwen2.5-Math-PRM-7B | TELE16+GAP | 48.13 | 11.36 | 90.77 | 88.64 | 51.87 | 69.26 | 50.63 | 67.08 |
| ours | Qwen2.5-Math-PRM-7B | PRM native | 69.42 | 4.60 | 88.01 | 95.40 | 30.58 | 65.49 |  |  |
| ours | Qwen2.5-Math-PRM-7B | PRM+GAP | 58.45 | 7.86 | 89.38 | 92.14 | 41.55 | 68.01 | 47.70 | 68.26 |
| ours | Qwen2.5-Math-PRM-72B | C10 | 43.02 | 9.45 | 91.83 | 90.55 | 56.98 | 73.06 | 42.52 | 70.23 |
| ours | Qwen2.5-Math-PRM-72B | C13 | 36.89 | 13.68 | 92.59 | 86.32 | 63.11 | 71.39 | 43.14 | 70.00 |
| ours | Qwen2.5-Math-PRM-72B | AUTO+GAP | 45.78 | 11.36 | 91.18 | 88.64 | 54.22 | 70.18 | 48.29 | 68.02 |
| ours | Qwen2.5-Math-PRM-72B | TELE16+GAP | 46.68 | 11.52 | 91.01 | 88.48 | 53.32 | 69.68 | 49.28 | 67.62 |
| ours | Qwen2.5-Math-PRM-72B | PRM native | 61.34 | 6.22 | 89.09 | 93.78 | 38.66 | 68.18 |  |  |
| ours | Qwen2.5-Math-PRM-72B | PRM+GAP | 54.73 | 8.08 | 89.97 | 91.92 | 45.27 | 69.49 | 45.25 | 69.22 |
| ours | PURE-PRM-7B | C10 | 48.35 | 10.51 | 90.81 | 89.49 | 51.65 | 69.93 | 49.56 | 67.52 |
| ours | PURE-PRM-7B | C13 | 43.20 | 13.21 | 91.47 | 86.79 | 56.80 | 69.52 | 49.24 | 67.65 |
| ours | PURE-PRM-7B | AUTO+GAP | 51.37 | 10.10 | 90.33 | 89.90 | 48.63 | 69.06 | 51.37 | 66.81 |
| ours | PURE-PRM-7B | TELE16+GAP | 52.01 | 10.20 | 90.22 | 89.80 | 47.99 | 68.71 | 52.15 | 66.48 |
| ours | PURE-PRM-7B | PRM native | 63.43 | 8.24 | 88.54 | 91.76 | 36.57 | 65.31 |  |  |
| ours | PURE-PRM-7B | PRM+GAP | 55.34 | 11.43 | 89.53 | 88.57 | 44.66 | 66.24 | 52.24 | 66.41 |
| ours | RLHFlow-PRM-Mistral-8B | C10 | 60.40 | 7.75 | 89.08 | 92.25 | 39.60 | 67.20 | 56.31 | 64.77 |
| ours | RLHFlow-PRM-Mistral-8B | C13 | 46.38 | 16.41 | 90.59 | 83.59 | 53.62 | 65.70 | 56.92 | 64.52 |
| ours | RLHFlow-PRM-Mistral-8B | AUTO+GAP | 53.98 | 12.48 | 89.65 | 87.52 | 46.02 | 65.92 | 57.81 | 64.15 |
| ours | RLHFlow-PRM-Mistral-8B | TELE16+GAP | 55.37 | 11.49 | 89.51 | 88.51 | 44.63 | 66.17 | 57.11 | 64.45 |
| ours | RLHFlow-PRM-Mistral-8B | PRM native | 82.12 | 9.72 | 85.45 | 90.28 | 17.88 | 54.43 |  |  |
| ours | RLHFlow-PRM-Mistral-8B | PRM+GAP | 68.07 | 13.03 | 87.22 | 86.97 | 31.93 | 59.39 | 77.14 | 55.26 |
| published | Qwen2.5-Math-PRM-7B | Baseline (Qwen-PRM-7B) | 69.34 | 4.27 | 89.40 | 95.36 | 30.66 | 65.50 |  |  |
| published | Qwen2.5-Math-PRM-7B re-trained | PRISM | 47.13 | 12.69 | 91.93 | 87.30 | 52.86 | 68.00 | 47.13 | 68.00 |

## 3. Paired bootstrap of overall PRMScore (2000 draws; PRMBench grouped by 707 source groups, Socratic by source problem)

| benchmark | PRM | contrast | delta PRMScore [95% CI] | delta within-AUC [95% CI] |
|---|---|---|---|---|
| prmbench | Qwen2.5-Math-PRM-7B | C10 - AUTO+GAP | +1.61 [+1.21, +2.01] | +0.0186 [+0.0161, +0.0211] |
| prmbench | Qwen2.5-Math-PRM-7B | C13 - AUTO+GAP | +1.08 [+0.69, +1.48] | +0.0195 [+0.0168, +0.0222] |
| prmbench | Qwen2.5-Math-PRM-7B | C10 - TELE16+GAP | +2.21 [+1.77, +2.68] | +0.0253 [+0.0224, +0.0281] |
| prmbench | Qwen2.5-Math-PRM-7B | C13 - TELE16+GAP | +1.69 [+1.26, +2.14] | +0.0262 [+0.0232, +0.0292] |
| prmbench | Qwen2.5-Math-PRM-7B | C13 - C10 | -0.53 [-0.81, -0.24] | +0.0009 [-0.0001, +0.0020] |
| prmbench | Qwen2.5-Math-PRM-7B | C10 - PRM native | +5.98 [+5.50, +6.48] | +0.0417 [+0.0374, +0.0459] |
| prmbench | Qwen2.5-Math-PRM-7B | C13 - PRM native | +5.45 [+4.96, +5.97] | +0.0426 [+0.0384, +0.0467] |
| prmbench | Qwen2.5-Math-PRM-7B | C10 - PRM+GAP | +3.46 [+3.03, +3.92] | +0.0417 [+0.0374, +0.0459] |
| prmbench | Qwen2.5-Math-PRM-7B | C13 - PRM+GAP | +2.94 [+2.51, +3.37] | +0.0426 [+0.0384, +0.0467] |
| prmbench | Qwen2.5-Math-PRM-72B | C10 - AUTO+GAP | +2.88 [+2.46, +3.29] | +0.0275 [+0.0245, +0.0304] |
| prmbench | Qwen2.5-Math-PRM-72B | C13 - AUTO+GAP | +1.22 [+0.81, +1.62] | +0.0249 [+0.0222, +0.0277] |
| prmbench | Qwen2.5-Math-PRM-72B | C10 - TELE16+GAP | +3.37 [+2.93, +3.81] | +0.0322 [+0.0291, +0.0352] |
| prmbench | Qwen2.5-Math-PRM-72B | C13 - TELE16+GAP | +1.71 [+1.31, +2.12] | +0.0297 [+0.0268, +0.0324] |
| prmbench | Qwen2.5-Math-PRM-72B | C13 - C10 | -1.66 [-1.97, -1.36] | -0.0026 [-0.0035, -0.0016] |
| prmbench | Qwen2.5-Math-PRM-72B | C10 - PRM native | +4.88 [+4.43, +5.31] | +0.0605 [+0.0556, +0.0656] |
| prmbench | Qwen2.5-Math-PRM-72B | C13 - PRM native | +3.22 [+2.71, +3.73] | +0.0579 [+0.0528, +0.0630] |
| prmbench | Qwen2.5-Math-PRM-72B | C10 - PRM+GAP | +3.56 [+3.13, +4.00] | +0.0605 [+0.0556, +0.0656] |
| prmbench | Qwen2.5-Math-PRM-72B | C13 - PRM+GAP | +1.90 [+1.42, +2.40] | +0.0579 [+0.0528, +0.0630] |
| prmbench | PURE-PRM-7B | C10 - AUTO+GAP | +0.87 [+0.49, +1.24] | +0.0191 [+0.0167, +0.0215] |
| prmbench | PURE-PRM-7B | C13 - AUTO+GAP | +0.46 [+0.08, +0.85] | +0.0217 [+0.0192, +0.0241] |
| prmbench | PURE-PRM-7B | C10 - TELE16+GAP | +1.22 [+0.83, +1.60] | +0.0263 [+0.0236, +0.0290] |
| prmbench | PURE-PRM-7B | C13 - TELE16+GAP | +0.81 [+0.41, +1.21] | +0.0289 [+0.0260, +0.0317] |
| prmbench | PURE-PRM-7B | C13 - C10 | -0.41 [-0.68, -0.12] | +0.0025 [+0.0018, +0.0033] |
| prmbench | PURE-PRM-7B | C10 - PRM native | +4.62 [+4.10, +5.13] | +0.0553 [+0.0492, +0.0611] |
| prmbench | PURE-PRM-7B | C13 - PRM native | +4.21 [+3.70, +4.72] | +0.0578 [+0.0520, +0.0634] |
| prmbench | PURE-PRM-7B | C10 - PRM+GAP | +3.69 [+3.20, +4.17] | +0.0553 [+0.0492, +0.0611] |
| prmbench | PURE-PRM-7B | C13 - PRM+GAP | +3.28 [+2.82, +3.74] | +0.0578 [+0.0520, +0.0634] |
| prmbench | RLHFlow-PRM-Mistral-8B | C10 - AUTO+GAP | +1.27 [+0.87, +1.70] | +0.0168 [+0.0143, +0.0194] |
| prmbench | RLHFlow-PRM-Mistral-8B | C13 - AUTO+GAP | -0.23 [-0.67, +0.20] | +0.0134 [+0.0103, +0.0165] |
| prmbench | RLHFlow-PRM-Mistral-8B | C10 - TELE16+GAP | +1.02 [+0.61, +1.46] | +0.0147 [+0.0114, +0.0181] |
| prmbench | RLHFlow-PRM-Mistral-8B | C13 - TELE16+GAP | -0.47 [-0.94, -0.00] | +0.0113 [+0.0073, +0.0154] |
| prmbench | RLHFlow-PRM-Mistral-8B | C13 - C10 | -1.50 [-1.87, -1.13] | -0.0034 [-0.0049, -0.0019] |
| prmbench | RLHFlow-PRM-Mistral-8B | C10 - PRM native | +12.77 [+12.13, +13.38] | +0.1191 [+0.1117, +0.1267] |
| prmbench | RLHFlow-PRM-Mistral-8B | C13 - PRM native | +11.27 [+10.68, +11.86] | +0.1158 [+0.1087, +0.1227] |
| prmbench | RLHFlow-PRM-Mistral-8B | C10 - PRM+GAP | +7.81 [+7.16, +8.47] | +0.1191 [+0.1117, +0.1267] |
| prmbench | RLHFlow-PRM-Mistral-8B | C13 - PRM+GAP | +6.31 [+5.74, +6.90] | +0.1158 [+0.1087, +0.1227] |
| socratic | Qwen2.5-Math-PRM-7B | C10 - AUTO+GAP | +7.21 [+6.52, +7.90] | +0.1062 [+0.0991, +0.1142] |
| socratic | Qwen2.5-Math-PRM-7B | C13 - AUTO+GAP | +3.61 [+3.05, +4.13] | +0.0501 [+0.0464, +0.0542] |
| socratic | Qwen2.5-Math-PRM-7B | C10 - TELE16+GAP | +8.22 [+7.48, +8.93] | +0.1162 [+0.1087, +0.1244] |
| socratic | Qwen2.5-Math-PRM-7B | C13 - TELE16+GAP | +4.62 [+4.07, +5.18] | +0.0601 [+0.0560, +0.0645] |
| socratic | Qwen2.5-Math-PRM-7B | C13 - C10 | -3.60 [-4.17, -3.05] | -0.0561 [-0.0618, -0.0507] |
| socratic | Qwen2.5-Math-PRM-7B | C10 - PRM native | +4.59 [+3.99, +5.21] | +0.0045 [+0.0016, +0.0075] |
| socratic | Qwen2.5-Math-PRM-7B | C13 - PRM native | +0.99 [+0.25, +1.74] | -0.0516 [-0.0578, -0.0453] |
| socratic | Qwen2.5-Math-PRM-7B | C10 - PRM+GAP | +2.59 [+2.03, +3.10] | +0.0045 [+0.0016, +0.0075] |
| socratic | Qwen2.5-Math-PRM-7B | C13 - PRM+GAP | -1.02 [-1.74, -0.29] | -0.0516 [-0.0578, -0.0453] |
| socratic | Qwen2.5-Math-PRM-72B | C10 - AUTO+GAP | -0.27 [-0.83, +0.29] | -0.0028 [-0.0071, +0.0015] |
| socratic | Qwen2.5-Math-PRM-72B | C13 - AUTO+GAP | -0.54 [-1.07, +0.01] | -0.0192 [-0.0228, -0.0157] |
| socratic | Qwen2.5-Math-PRM-72B | C10 - TELE16+GAP | +1.49 [+0.96, +2.03] | +0.0218 [+0.0177, +0.0258] |
| socratic | Qwen2.5-Math-PRM-72B | C13 - TELE16+GAP | +1.21 [+0.73, +1.73] | +0.0053 [+0.0024, +0.0083] |
| socratic | Qwen2.5-Math-PRM-72B | C13 - C10 | -0.27 [-0.64, +0.12] | -0.0165 [-0.0186, -0.0142] |
| socratic | Qwen2.5-Math-PRM-72B | C10 - PRM native | -11.81 [-12.73, -10.94] | -0.1556 [-0.1671, -0.1442] |
| socratic | Qwen2.5-Math-PRM-72B | C13 - PRM native | -12.09 [-13.00, -11.20] | -0.1721 [-0.1839, -0.1605] |
| socratic | Qwen2.5-Math-PRM-72B | C10 - PRM+GAP | -11.58 [-12.56, -10.69] | -0.1556 [-0.1671, -0.1442] |
| socratic | Qwen2.5-Math-PRM-72B | C13 - PRM+GAP | -11.85 [-12.81, -10.95] | -0.1721 [-0.1839, -0.1605] |
| socratic | PURE-PRM-7B | C10 - AUTO+GAP | +3.92 [+3.37, +4.49] | +0.0885 [+0.0832, +0.0938] |
| socratic | PURE-PRM-7B | C13 - AUTO+GAP | +3.76 [+3.28, +4.32] | +0.0705 [+0.0663, +0.0745] |
| socratic | PURE-PRM-7B | C10 - TELE16+GAP | +3.46 [+2.89, +4.05] | +0.0807 [+0.0754, +0.0859] |
| socratic | PURE-PRM-7B | C13 - TELE16+GAP | +3.30 [+2.77, +3.83] | +0.0626 [+0.0587, +0.0665] |
| socratic | PURE-PRM-7B | C13 - C10 | -0.16 [-0.57, +0.21] | -0.0181 [-0.0206, -0.0156] |
| socratic | PURE-PRM-7B | C10 - PRM native | +3.67 [+2.60, +4.79] | -0.0471 [-0.0574, -0.0370] |
| socratic | PURE-PRM-7B | C13 - PRM native | +3.51 [+2.43, +4.65] | -0.0652 [-0.0757, -0.0545] |
| socratic | PURE-PRM-7B | C10 - PRM+GAP | -3.21 [-4.04, -2.41] | -0.0471 [-0.0574, -0.0370] |
| socratic | PURE-PRM-7B | C13 - PRM+GAP | -3.37 [-4.19, -2.55] | -0.0652 [-0.0757, -0.0545] |
| socratic | RLHFlow-PRM-Mistral-8B | C10 - AUTO+GAP | -1.79 [-2.44, -1.04] | -0.0042 [-0.0102, +0.0023] |
| socratic | RLHFlow-PRM-Mistral-8B | C13 - AUTO+GAP | -15.02 [-16.09, -13.92] | -0.1392 [-0.1559, -0.1211] |
| socratic | RLHFlow-PRM-Mistral-8B | C10 - TELE16+GAP | -1.66 [-2.35, -0.93] | -0.0041 [-0.0105, +0.0026] |
| socratic | RLHFlow-PRM-Mistral-8B | C13 - TELE16+GAP | -14.89 [-16.00, -13.76] | -0.1391 [-0.1561, -0.1206] |
| socratic | RLHFlow-PRM-Mistral-8B | C13 - C10 | -13.24 [-14.21, -12.25] | -0.1350 [-0.1500, -0.1190] |
| socratic | RLHFlow-PRM-Mistral-8B | C10 - PRM native | +7.75 [+6.85, +8.65] | +0.0417 [+0.0283, +0.0546] |
| socratic | RLHFlow-PRM-Mistral-8B | C13 - PRM native | -5.49 [-6.43, -4.49] | -0.0933 [-0.1053, -0.0812] |
| socratic | RLHFlow-PRM-Mistral-8B | C10 - PRM+GAP | +5.49 [+4.55, +6.40] | +0.0417 [+0.0283, +0.0546] |
| socratic | RLHFlow-PRM-Mistral-8B | C13 - PRM+GAP | -7.75 [-8.74, -6.79] | -0.0933 [-0.1053, -0.0812] |

## 4. Socratic-PRMBench: overall and per reasoning pattern (mean of the paper's subtype PRMScores; subtype columns in the CSV)

| source | model | row | Overall | Transformation | Decomposition | Regather | Deduction | Integration | Verification |
|---|---|---|---|---|---|---|---|---|---|
| ours | Qwen2.5-Math-PRM-7B | C10 | 72.69 | 62.19 | 64.94 | 71.00 | 75.90 | 79.23 | 73.39 |
| ours | Qwen2.5-Math-PRM-7B | C13 | 69.08 | 59.71 | 64.94 | 71.75 | 72.44 | 67.16 | 70.77 |
| ours | Qwen2.5-Math-PRM-7B | AUTO+GAP | 65.48 | 54.39 | 61.40 | 69.99 | 67.50 | 66.68 | 65.94 |
| ours | Qwen2.5-Math-PRM-7B | TELE16+GAP | 64.47 | 53.39 | 60.67 | 69.13 | 66.02 | 65.91 | 65.07 |
| ours | Qwen2.5-Math-PRM-7B | PRM native | 68.09 | 60.26 | 57.49 | 60.39 | 70.84 | 78.92 | 66.04 |
| ours | Qwen2.5-Math-PRM-7B | PRM+GAP | 70.10 | 60.32 | 60.40 | 69.16 | 72.09 | 82.90 | 66.90 |
| ours | Qwen2.5-Math-PRM-72B | C10 | 60.14 | 54.93 | 54.56 | 62.14 | 65.69 | 55.30 | 57.32 |
| ours | Qwen2.5-Math-PRM-72B | C13 | 59.87 | 55.75 | 53.95 | 63.93 | 64.85 | 54.72 | 56.34 |
| ours | Qwen2.5-Math-PRM-72B | AUTO+GAP | 60.41 | 54.57 | 55.61 | 66.27 | 63.49 | 56.84 | 59.50 |
| ours | Qwen2.5-Math-PRM-72B | TELE16+GAP | 58.65 | 53.89 | 54.15 | 63.95 | 61.77 | 54.24 | 57.44 |
| ours | Qwen2.5-Math-PRM-72B | PRM native | 71.96 | 65.50 | 59.64 | 64.22 | 74.87 | 80.49 | 70.09 |
| ours | Qwen2.5-Math-PRM-72B | PRM+GAP | 71.72 | 63.25 | 60.89 | 69.05 | 74.67 | 82.47 | 69.06 |
| ours | PURE-PRM-7B | C10 | 67.38 | 53.45 | 61.72 | 70.02 | 69.44 | 73.22 | 71.16 |
| ours | PURE-PRM-7B | C13 | 67.21 | 54.35 | 61.53 | 70.89 | 68.64 | 72.76 | 70.71 |
| ours | PURE-PRM-7B | AUTO+GAP | 63.45 | 53.96 | 59.69 | 68.83 | 63.25 | 66.29 | 66.53 |
| ours | PURE-PRM-7B | TELE16+GAP | 63.92 | 54.42 | 59.25 | 69.36 | 64.13 | 67.07 | 66.41 |
| ours | PURE-PRM-7B | PRM native | 63.71 | 54.55 | 55.72 | 55.99 | 67.14 | 65.84 | 72.99 |
| ours | PURE-PRM-7B | PRM+GAP | 70.59 | 57.32 | 58.38 | 56.94 | 76.97 | 82.94 | 76.96 |
| ours | RLHFlow-PRM-Mistral-8B | C10 | 55.87 | 50.64 | 52.86 | 63.56 | 52.09 | 59.63 | 60.80 |
| ours | RLHFlow-PRM-Mistral-8B | C13 | 42.64 | 44.15 | 45.16 | 34.10 | 39.98 | 46.97 | 44.77 |
| ours | RLHFlow-PRM-Mistral-8B | AUTO+GAP | 57.66 | 55.48 | 52.88 | 63.20 | 58.79 | 53.50 | 60.66 |
| ours | RLHFlow-PRM-Mistral-8B | TELE16+GAP | 57.53 | 55.28 | 53.00 | 63.55 | 58.70 | 52.46 | 60.19 |
| ours | RLHFlow-PRM-Mistral-8B | PRM native | 48.12 | 51.17 | 44.63 | 42.72 | 45.38 | 52.37 | 50.91 |
| ours | RLHFlow-PRM-Mistral-8B | PRM+GAP | 50.38 | 53.88 | 44.03 | 44.11 | 47.74 | 58.53 | 56.24 |
| published | Skywork-PRM-7B | paper | 43.60 | 38.55 | 41.07 | 42.97 | 41.35 | 41.23 | 47.30 |
| published | ReasonEval-7B | paper | 61.90 | 50.90 | 54.37 | 53.90 | 64.02 | 73.18 | 62.95 |
| published | RLHFlow-PRM-Mistral-8B | paper | 48.80 | 51.65 | 45.53 | 43.77 | 45.95 | 53.05 | 51.30 |
| published | RLHFlow-PRM-Deepseek-8B | paper | 51.50 | 49.15 | 48.50 | 48.53 | 50.02 | 59.75 | 46.75 |
| published | MathShepherd-Mistral-7B | paper | 64.40 | 52.70 | 57.83 | 58.30 | 65.68 | 67.42 | 72.40 |
| published | Qwen2.5-Math-PRM-7B | paper | 68.00 | 60.05 | 57.23 | 59.17 | 71.03 | 79.17 | 65.75 |
| published | GPT-4o | paper | 70.80 | 61.45 | 65.33 | 65.63 | 68.37 | 73.90 | 75.10 |
| published | Deepseek-R1 | paper | 73.00 | 62.25 | 64.97 | 63.43 | 74.68 | 75.83 | 76.05 |
| published | QwQ-32B | paper | 73.80 | 64.40 | 65.90 | 64.97 | 75.25 | 80.17 | 75.75 |
| published | Gemini-2.5-Pro | paper | 73.50 | 63.35 | 65.73 | 66.00 | 73.73 | 78.98 | 78.15 |
| published | o3-mini | paper | 75.70 | 64.90 | 65.23 | 67.20 | 78.92 | 81.25 | 74.90 |

## 5. Other papers' PRMBench protocols on our continuous scores

| protocol | PRM | row | value | note |
|---|---|---|---|---|
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-7B | PRM native | 68.17 | fold sd 0.96 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-7B | C10 | 68.96 | fold sd 1.37 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-7B | C13 | 68.93 | fold sd 1.33 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-7B | AUTO | 67.55 | fold sd 1.13 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-7B | TELE16 | 67.18 | fold sd 1.28 |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-7B | PRM native | 0.7999 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-7B | PRM native | 4.83 | sd 0.27; risk 0.61% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-7B | C10 | 0.8081 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-7B | C10 | 24.03 | sd 1.90; risk 4.90% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-7B | C13 | 0.8095 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-7B | C13 | 24.13 | sd 1.91; risk 4.97% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-7B | AUTO | 0.7806 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-7B | AUTO | 21.64 | sd 1.92; risk 5.00% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-7B | TELE16 | 0.7730 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-7B | TELE16 | 20.84 | sd 1.91; risk 4.87% |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-7B | PRM | 78.81 | bal acc 54.54; AUROC 0.642 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-7B | PRM | 54.74 | plain acc 81.83 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-7B | C10 | 74.26 | bal acc 74.68; AUROC 0.808 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-7B | C10 | 71.65 | plain acc 85.88 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-7B | C13 | 74.00 | bal acc 74.04; AUROC 0.803 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-7B | C13 | 73.22 | plain acc 83.43 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-7B | AUTO | 75.84 | bal acc 75.57; AUROC 0.815 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-7B | AUTO | 72.33 | plain acc 85.23 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-7B | TELE16 | 76.18 | bal acc 75.73; AUROC 0.816 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-7B | TELE16 | 72.34 | plain acc 85.59 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-72B | PRM native | 69.23 | fold sd 1.21 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-72B | C10 | 70.46 | fold sd 1.21 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-72B | C13 | 70.07 | fold sd 1.22 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-72B | AUTO | 67.95 | fold sd 1.08 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | Qwen2.5-Math-PRM-72B | TELE16 | 67.58 | fold sd 1.06 |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-72B | PRM native | 0.7844 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-72B | PRM native | 20.37 | sd 0.52; risk 7.34% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-72B | C10 | 0.8144 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-72B | C10 | 24.13 | sd 1.97; risk 4.73% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-72B | C13 | 0.8117 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-72B | C13 | 23.42 | sd 1.96; risk 4.71% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-72B | AUTO | 0.7800 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-72B | AUTO | 20.53 | sd 1.70; risk 4.58% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | Qwen2.5-Math-PRM-72B | TELE16 | 0.7736 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | Qwen2.5-Math-PRM-72B | TELE16 | 19.96 | sd 1.67; risk 4.57% |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-72B | PRM | 82.93 | bal acc 56.09; AUROC 0.668 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-72B | PRM | 58.72 | plain acc 83.91 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-72B | C10 | 76.70 | bal acc 76.63; AUROC 0.829 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-72B | C10 | 74.42 | plain acc 88.24 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-72B | C13 | 76.43 | bal acc 76.63; AUROC 0.827 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-72B | C13 | 76.99 | plain acc 84.66 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-72B | AUTO | 76.28 | bal acc 76.58; AUROC 0.829 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-72B | AUTO | 75.25 | plain acc 86.76 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | Qwen2.5-Math-PRM-72B | TELE16 | 75.61 | bal acc 75.87; AUROC 0.823 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | Qwen2.5-Math-PRM-72B | TELE16 | 73.87 | plain acc 85.85 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | PURE-PRM-7B | PRM native | 66.24 | fold sd 0.93 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | PURE-PRM-7B | C10 | 67.47 | fold sd 1.54 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | PURE-PRM-7B | C13 | 67.66 | fold sd 1.57 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | PURE-PRM-7B | AUTO | 66.81 | fold sd 1.39 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | PURE-PRM-7B | TELE16 | 66.56 | fold sd 1.29 |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | PURE-PRM-7B | PRM native | 0.7811 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | PURE-PRM-7B | PRM native | 13.73 | sd 1.73; risk 3.36% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | PURE-PRM-7B | C10 | 0.7760 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | PURE-PRM-7B | C10 | 21.44 | sd 1.76; risk 4.88% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | PURE-PRM-7B | C13 | 0.7800 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | PURE-PRM-7B | C13 | 21.12 | sd 1.74; risk 4.83% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | PURE-PRM-7B | AUTO | 0.7477 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | PURE-PRM-7B | AUTO | 18.87 | sd 1.70; risk 4.90% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | PURE-PRM-7B | TELE16 | 0.7395 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | PURE-PRM-7B | TELE16 | 18.39 | sd 1.59; risk 5.04% |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | PURE-PRM-7B | PRM | 75.14 | bal acc 57.18; AUROC 0.650 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | PURE-PRM-7B | PRM | 53.29 | plain acc 79.80 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | PURE-PRM-7B | C10 | 74.69 | bal acc 74.77; AUROC 0.805 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | PURE-PRM-7B | C10 | 72.44 | plain acc 86.81 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | PURE-PRM-7B | C13 | 74.54 | bal acc 74.53; AUROC 0.803 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | PURE-PRM-7B | C13 | 73.68 | plain acc 84.42 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | PURE-PRM-7B | AUTO | 76.40 | bal acc 75.62; AUROC 0.810 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | PURE-PRM-7B | AUTO | 73.65 | plain acc 86.71 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | PURE-PRM-7B | TELE16 | 76.37 | bal acc 75.56; AUROC 0.812 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | PURE-PRM-7B | TELE16 | 73.86 | plain acc 86.83 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | RLHFlow-PRM-Mistral-8B | PRM native | 55.79 | fold sd 0.85 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | RLHFlow-PRM-Mistral-8B | C10 | 64.79 | fold sd 1.12 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | RLHFlow-PRM-Mistral-8B | C13 | 64.58 | fold sd 1.27 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | RLHFlow-PRM-Mistral-8B | AUTO | 64.20 | fold sd 0.87 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | RLHFlow-PRM-Mistral-8B | TELE16 | 64.51 | fold sd 0.84 |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | RLHFlow-PRM-Mistral-8B | PRM native | 0.6307 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | RLHFlow-PRM-Mistral-8B | PRM native | 8.35 | sd 1.12; risk 4.49% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | RLHFlow-PRM-Mistral-8B | C10 | 0.7225 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | RLHFlow-PRM-Mistral-8B | C10 | 17.44 | sd 1.19; risk 4.48% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | RLHFlow-PRM-Mistral-8B | C13 | 0.7234 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | RLHFlow-PRM-Mistral-8B | C13 | 16.73 | sd 0.94; risk 4.28% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | RLHFlow-PRM-Mistral-8B | AUTO | 0.7089 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | RLHFlow-PRM-Mistral-8B | AUTO | 15.10 | sd 1.57; risk 4.38% |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | RLHFlow-PRM-Mistral-8B | TELE16 | 0.7103 |  |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | RLHFlow-PRM-Mistral-8B | TELE16 | 17.05 | sd 1.89; risk 4.53% |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | RLHFlow-PRM-Mistral-8B | PRM | 54.56 | bal acc 52.72; AUROC 0.458 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | RLHFlow-PRM-Mistral-8B | PRM | 49.55 | plain acc 76.22 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | RLHFlow-PRM-Mistral-8B | C10 | 68.68 | bal acc 69.75; AUROC 0.755 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | RLHFlow-PRM-Mistral-8B | C10 | 67.15 | plain acc 86.48 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | RLHFlow-PRM-Mistral-8B | C13 | 67.16 | bal acc 68.48; AUROC 0.738 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | RLHFlow-PRM-Mistral-8B | C13 | 68.37 | plain acc 79.61 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | RLHFlow-PRM-Mistral-8B | AUTO | 69.35 | bal acc 70.23; AUROC 0.766 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | RLHFlow-PRM-Mistral-8B | AUTO | 70.24 | plain acc 83.13 |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | RLHFlow-PRM-Mistral-8B | TELE16 | 72.35 | bal acc 72.09; AUROC 0.777 |
| SLIDER: redundancy class, balanced accuracy of the deployed label-free flags | RLHFlow-PRM-Mistral-8B | TELE16 | 69.63 | plain acc 84.66 |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | published: GPT-4o-mini entailment | ARES (published T1) | 64.00 | not reproduced; subset/backbone may differ |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | published: Qwen3-4B entailment | ARES (published T1) | 63.60 | not reproduced; subset/backbone may differ |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | published: Qwen2.5-Math-PRM-7B | PRM alone (published A7, unknown subset) | 74.90 | not reproduced; subset/backbone may differ |
| ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100) | published: Qwen2.5-Math-PRM-7B | ARES on PRM (published A7) | 73.60 | not reproduced; subset/backbone may differ |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | published: Qwen2.5-Math-PRM-7B + Llama-3.1-8B | Trace+PRM LR (published T6) | 0.8336 | not reproduced; subset/backbone may differ |
| CROP: pooled step AUROC (5000-trace subset, 10 seeds) | published: Qwen2.5-Math-PRM-7B | Direct PRM (published T6) | 0.8010 | not reproduced; subset/backbone may differ |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | published: Qwen2.5-Math-PRM-7B + Llama-3.1-8B | Trace+PRM LR (published T6) | 21.80 | not reproduced; subset/backbone may differ |
| CROP: prefix kept % at alpha=.05 (label-calibrated lambda) | published: Qwen2.5-Math-PRM-7B | Direct PRM (published T6, fixed grid) | 4.80 | not reproduced; subset/backbone may differ |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | published: MiniLM + GPT-4o-mini variants | Step-RRI (published Fig. 7) | 61.91 | not reproduced; subset/backbone may differ |
| SLIDER: redundancy class, accuracy with class-balanced LR threshold | published: MiniLM | Cosine (published Fig. 7) | 51.60 | not reproduced; subset/backbone may differ |

## 6. Published PRMBench overall leaderboard (context, not reproduced)

| row | PRMScore | access | source |
|---|---|---|---|
| Qwen2.5-Math-PRM-7B | 65.5 | trained PRM | PRMBench T3 |
| Qwen2.5-Math-PRM-72B | 68.2 | trained PRM | PRMBench T3 |
| PURE-PRM-7B | 65.3 | trained PRM | PRMBench T3 |
| RLHFlow-PRM-Mistral-8B | 54.4 | trained PRM | PRMBench T3 |
| PRISM (re-trained Qwen-PRM-7B) | 68.0 | supervised re-training | PRISM T2 |
| PathFinder-PRM-7B | 67.7 | trained PRM | PathFinder T1 |
| R-PRM-7B-DPO | 66.8 | trained generative PRM, ~10 samples/step | R-PRM T2 |
| ActPRM-X | 66.7 | trained PRM | ActPRM T2 |
| Gemini-2.0-thinking-exp-1219 | 68.8 | prompted critic | PRMBench T3 |
| o1-mini (394-sample subset) | 68.8 | prompted critic | PRMBench T3 |
| GPT-4o | 66.8 | prompted critic | PRMBench T3 |
| Human (450 instances) | 83.8 | human | PRMBench T3 |
