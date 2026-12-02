
#### processbench - original score (single calibration)

| arm | pairs | tau (in-sample; cross-fit fold0 / fold1) | dev in-sample | cross-fitted | delta vs all in-sample [95% CI] | delta vs all cross-fitted [95% CI] | opened in-sample / cross-fit | exact / clean (in-sample) |
|---|---|---|---|---|---|---|---|---|
| all | 2111 | 1.402; 1.513 / 1.398 | 43.64 | 43.85 | - | - | 67.4% / 66.6% | 350 / 358 |
| clean_prefix | 1091 | 0.898; 1.337 / 0.906 | 40.12 | 42.31 | -3.52 [-5.37, -1.96] | -1.54 [-2.88, -0.23] | 76.7% / 72.3% | 374 / 271 |
| clean_answer | 748 | 1.399; 1.349 / 1.326 | 43.76 | 43.67 | +0.12 [+0.00, +0.32] | -0.17 [-1.00, +0.65] | 67.4% / 68.8% | 352 / 358 |
| random (50 draws; median [5-95%]) | 1091 | 1.516 [1.394, 1.881] | 43.74 [42.24, 43.84] | 43.79 [42.64, 44.03] | at median tau +0.13 [-0.87, +1.04] | at median tau -0.15 [-0.40, +0.03] | 65.2% / 66.8% | 345 / 377 |
| random_matched (50 draws; median [5-95%]) | 1091 | 1.522 [1.392, 1.570] | 43.73 [43.46, 43.80] | 43.72 [42.53, 44.06] | at median tau +0.11 [-0.88, +1.04] | at median tau -0.15 [-0.40, +0.03] | 65.1% / 66.0% | 344 / 378 |
| ceiling (label-chosen tau) | - | 1.699; 1.665 / 1.774 | 44.28 | 43.44 | +0.64 [-0.83, +2.01] | -0.41 [-1.85, +0.97] | 61.8% / 61.7% | 338 / 402 |

clean_prefix minus random (at the median random tau): in-sample -3.65 [-5.77, -1.73], cross-fitted -1.39 [-2.75, -0.13]; share of random draws >= clean_prefix: in-sample 1.00, cross-fitted 0.98.
clean_prefix minus length/subset/family-matched random: in-sample -3.63 [-5.75, -1.71], cross-fitted -1.39 [-2.75, -0.13].
beta-grid ceiling: beta 0.46, tau 1.675, 44.09. Secondary procedure (in-sample): all tau 1.513 -> 43.77 (opened 65.2%); clean_prefix tau 0.903 -> 40.28 (opened 76.6%); clean_answer tau 1.325 -> 43.42 (opened 69.1%)

#### processbench - corrected score (median of 200 parent-bootstrap calibrations)

| arm | pairs | tau (in-sample; cross-fit fold0 / fold1) | dev in-sample | cross-fitted | delta vs all in-sample [95% CI] | delta vs all cross-fitted [95% CI] | opened in-sample / cross-fit | exact / clean (in-sample) |
|---|---|---|---|---|---|---|---|---|
| all | 2111 | 1.105; 1.205 / 1.133 | 43.77 | 44.81 | - | - | 74.7% / 73.4% | 380 / 315 |
| clean_prefix | 1091 | 0.686; 0.518 / 0.667 | 38.75 | 37.20 | -5.02 [-6.66, -3.55] | -7.62 [-9.68, -5.69] | 81.6% / 83.3% | 389 / 238 |
| clean_answer | 748 | 0.738; 0.731 / 0.907 | 39.41 | 40.30 | -4.36 [-5.84, -3.01] | -4.51 [-6.18, -3.14] | 80.9% / 79.5% | 389 / 247 |
| random (50 draws; median [5-95%]) | 1091 | 1.113 [0.927, 1.541] | 43.86 [41.97, 45.78] | 44.10 [42.43, 45.94] | at median tau +0.09 [-0.09, +0.28] | at median tau +0.09 [-0.17, +0.39] | 74.4% / 73.2% | 379 / 318 |
| random_matched (50 draws; median [5-95%]) | 1091 | 0.964 [0.901, 1.160] | 42.45 [41.39, 44.45] | 43.52 [41.59, 45.08] | at median tau -1.30 [-2.23, -0.38] | at median tau -2.44 [-3.58, -1.37] | 77.2% / 75.3% | 385 / 290 |
| ceiling (label-chosen tau) | - | 1.599; 1.443 / 1.564 | 45.92 | 45.52 | +2.16 [+0.48, +3.85] | +0.71 [-0.63, +2.03] | 66.0% / 68.2% | 363 / 387 |

clean_prefix minus random (at the median random tau): in-sample -5.11 [-6.73, -3.61], cross-fitted -7.71 [-9.79, -5.76]; share of random draws >= clean_prefix: in-sample 1.00, cross-fitted 1.00.
clean_prefix minus length/subset/family-matched random: in-sample -3.71 [-5.09, -2.54], cross-fitted -5.18 [-6.91, -3.62].
beta-grid ceiling: beta 0.44, tau 1.602, 45.86. Secondary procedure (in-sample): all tau 0.952 -> 42.28 (opened 77.3%); clean_prefix tau 0.578 -> 37.33 (opened 83.6%); clean_answer tau 0.875 -> 41.16 (opened 78.6%)

#### processbench - label-free host rules (stage 1 = each score's own all-pairs calibration)

| rule | pairs (original stage 1) | truly clean share | pairs (corrected stage 1) | truly clean share |
|---|---|---|---|---|
| (all pairs) | 2111 | 51.7% | 2111 | 51.7% |
| (i) first stage-1 flag after k or none | 1033 | 72.0% | 932 | 75.5% |
| (ii) first GAP flag after k (variant B) | 372 | 67.5% | 372 | 67.5% |
| (iii) no stage-1 flag | 691 | 75.7% | 517 | 81.4% |
| (iv) parent max score in lowest third | 709 | 75.0% | 690 | 77.2% |

Rule (i) first feasibility look, original: stage-2 tau 0.915 on 1033 pairs -> 40.33 in-sample (-3.31 [-5.10, -1.76] vs all; opened 76.5%), 42.65 cross-fitted (-1.19 [-2.42, +0.02]; opened 71.3%).

Rule (i) first feasibility look, corrected: stage-2 tau 0.467 on 932 pairs -> 35.05 in-sample (-8.72 [-11.16, -6.42] vs all; opened 85.9%), 32.85 cross-fitted (-11.96 [-14.79, -9.28]; opened 87.5%).

#### processbench - over-opening diagnostic

- original, tau_all 1.402: real opened clean 40.3% / error 82.3%; pseudo-clean opened all 56.8%, truly clean 36.5%, contaminated 78.6%, pseudo-wrong 65.0%; clean-parent pairs (n=748): A 33.4%, B 32.6%, C 40.2%
- original, tau_clean_prefix 0.898: real opened clean 54.8% / error 88.7%; pseudo-clean opened all 67.3%, truly clean 49.3%, contaminated 86.5%, pseudo-wrong 74.3%; clean-parent pairs (n=748): A 46.8%, B 45.6%, C 55.3%
  - original medians of max over GAP flags: truly clean prefixes 0.88, contaminated prefixes 2.71, clean-parent prefix A 0.75, B 0.69, C 1.12, real clean answers 1.08, real error answers 2.98; mean steps {'pseudo_prefix_all': 4.94126, 'pseudo_prefix_clean_parent': 4.609626, 'real_answers': 7.494395, 'real_clean_answers': 6.873333}
- corrected, tau_all 1.105: real opened clean 47.5% / error 89.6%; pseudo-clean opened all 58.4%, truly clean 35.4%, contaminated 82.9%, pseudo-wrong 65.2%; clean-parent pairs (n=748): A 34.1%, B 37.0%, C 48.9%
- corrected, tau_clean_prefix 0.686: real opened clean 60.3% / error 93.2%; pseudo-clean opened all 67.8%, truly clean 48.4%, contaminated 88.5%, pseudo-wrong 73.9%; clean-parent pairs (n=748): A 46.8%, B 49.2%, C 62.4%
  - corrected medians of max over GAP flags: truly clean prefixes 0.63, contaminated prefixes 2.70, clean-parent prefix A 0.59, B 0.68, C 1.05, real clean answers 1.02, real error answers 3.17; mean steps {'pseudo_prefix_all': 4.94126, 'pseudo_prefix_clean_parent': 4.609626, 'real_answers': 7.494395, 'real_clean_answers': 6.873333}

#### prmbench - original score (single calibration)

| arm | pairs | tau (in-sample; cross-fit fold0 / fold1) | dev in-sample | cross-fitted | delta vs all in-sample [95% CI] | delta vs all cross-fitted [95% CI] | opened in-sample / cross-fit |
|---|---|---|---|---|---|---|---|
| all | 6907 | 2.035; 2.038 / 1.892 | 68.91 | 69.04 | - | - | 82.4% / 83.5% |
| clean_prefix | 3535 | 1.910; 1.975 / 1.701 | 69.10 | 69.06 | +0.19 [+0.07, +0.32] | +0.03 [-0.07, +0.14] | 84.2% / 85.1% |
| clean_answer | 928 | 2.520; 2.104 / 2.566 | 67.81 | 68.25 | -1.10 [-1.41, -0.79] | -0.79 [-1.07, -0.51] | 74.5% / 77.5% |
| random (50 draws; median [5-95%]) | 3535 | 2.005 [1.874, 2.153] | 68.94 [68.66, 69.15] | 68.96 [68.64, 69.12] | at median tau +0.02 [-0.04, +0.08] | at median tau -0.02 [-0.08, +0.03] | 82.9% / 83.0% |
| random_matched (50 draws; median [5-95%]) | 3535 | 1.882 [1.466, 2.043] | 69.13 [68.91, 69.18] | 69.03 [68.87, 69.16] | at median tau +0.22 [+0.09, +0.36] | at median tau +0.11 [+0.02, +0.20] | 84.7% / 84.9% |
| ceiling (label-chosen tau) | - | 1.813; 1.831 / 1.759 | 69.21 | 69.14 | +0.31 [+0.14, +0.48] | +0.11 [-0.03, +0.25] | 85.5% / 85.7% |

clean_prefix minus random (at the median random tau): in-sample +0.17 [+0.07, +0.28], cross-fitted +0.05 [-0.07, +0.18]; share of random draws >= clean_prefix: in-sample 0.22, cross-fitted 0.16.
clean_prefix minus length/subset/family-matched random: in-sample -0.03 [-0.08, +0.03], cross-fitted -0.08 [-0.17, +0.00].
beta-grid ceiling: beta 0.51, tau 1.821, 69.19. Secondary procedure (in-sample): all tau 1.981 -> 68.98 (opened 83.1%); clean_prefix tau 1.906 -> 69.11 (opened 84.2%); clean_answer tau 2.236 -> 68.40 (opened 79.3%)

#### prmbench - corrected score (median of 200 parent-bootstrap calibrations)

| arm | pairs | tau (in-sample; cross-fit fold0 / fold1) | dev in-sample | cross-fitted | delta vs all in-sample [95% CI] | delta vs all cross-fitted [95% CI] | opened in-sample / cross-fit |
|---|---|---|---|---|---|---|---|
| all | 6907 | 1.809; 1.788 / 1.996 | 69.09 | 68.94 | - | - | 86.7% / 86.1% |
| clean_prefix | 3535 | 1.767; 1.816 / 1.506 | 69.09 | 69.04 | -0.00 [-0.07, +0.07] | +0.10 [-0.08, +0.29] | 87.5% / 88.2% |
| clean_answer | 928 | 2.347; 2.024 / 2.577 | 68.20 | 68.26 | -0.89 [-1.25, -0.55] | -0.68 [-0.98, -0.41] | 78.8% / 79.7% |
| random (50 draws; median [5-95%]) | 3535 | 1.827 [1.761, 2.109] | 69.06 [68.64, 69.11] | 68.91 [68.73, 69.09] | at median tau -0.02 [-0.07, +0.03] | at median tau -0.05 [-0.10, +0.00] | 86.5% / 85.9% |
| random_matched (50 draws; median [5-95%]) | 3535 | 1.492 [1.402, 1.778] | 68.93 [68.87, 69.09] | 68.97 [68.89, 69.04] | at median tau -0.16 [-0.34, +0.03] | at median tau +0.02 [-0.19, +0.24] | 89.9% / 89.6% |
| ceiling (label-chosen tau) | - | 1.791; 1.801 / 1.833 | 69.12 | 69.05 | +0.03 [-0.01, +0.08] | +0.11 [+0.00, +0.23] | 87.3% / 86.8% |

clean_prefix minus random (at the median random tau): in-sample +0.02 [-0.06, +0.10], cross-fitted +0.14 [-0.04, +0.34]; share of random draws >= clean_prefix: in-sample 0.22, cross-fitted 0.28.
clean_prefix minus length/subset/family-matched random: in-sample +0.16 [+0.00, +0.31], cross-fitted +0.08 [-0.02, +0.18].
beta-grid ceiling: beta 0.50, tau 1.809, 69.09. Secondary procedure (in-sample): all tau 1.809 -> 69.09 (opened 86.8%); clean_prefix tau 1.782 -> 69.09 (opened 87.3%); clean_answer tau 2.585 -> 67.56 (opened 74.8%)

#### prmbench - label-free host rules (stage 1 = each score's own all-pairs calibration)

| rule | pairs (original stage 1) | truly clean share | pairs (corrected stage 1) | truly clean share |
|---|---|---|---|---|
| (all pairs) | 6907 | 51.2% | 6907 | 51.2% |
| (i) first stage-1 flag after k or none | 3637 | 77.2% | 3481 | 78.7% |
| (ii) first GAP flag after k (variant B) | 2540 | 84.4% | 2540 | 84.4% |
| (iii) no stage-1 flag | 1207 | 63.8% | 906 | 63.8% |
| (iv) parent max score in lowest third | 2291 | 58.9% | 2290 | 57.6% |

Rule (i) first feasibility look, original: stage-2 tau 2.038 on 3637 pairs -> 68.92 in-sample (+0.01 [+0.00, +0.02] vs all; opened 82.4%), 69.04 cross-fitted (+0.00 [+0.00, +0.00]; opened 83.5%).

Rule (i) first feasibility look, corrected: stage-2 tau 1.634 on 3481 pairs -> 68.98 in-sample (-0.11 [-0.24, +0.03] vs all; opened 88.8%), 69.03 cross-fitted (+0.09 [-0.07, +0.26]; opened 87.9%).

#### prmbench - over-opening diagnostic

- original, tau_all 2.035: real opened clean 53.1% / error 87.0%; pseudo-clean opened all 54.7%, truly clean 29.6%, contaminated 81.0%, pseudo-wrong 63.7%; clean-parent pairs (n=928): A 39.9%, B 34.8%, C 53.2%
- original, tau_clean_prefix 1.910: real opened clean 57.3% / error 88.4%; pseudo-clean opened all 57.3%, truly clean 32.8%, contaminated 83.0%, pseudo-wrong 66.5%; clean-parent pairs (n=928): A 43.2%, B 37.1%, C 57.4%
  - original medians of max over GAP flags: truly clean prefixes 1.33, contaminated prefixes 3.39, clean-parent prefix A 1.68, B 1.28, C 2.12, real clean answers 2.12, real error answers 3.73; mean steps {'pseudo_prefix_all': 7.83466, 'pseudo_prefix_clean_parent': 8.309267, 'real_answers': 13.601886, 'real_clean_answers': 14.496829}
- corrected, tau_all 1.809: real opened clean 63.8% / error 90.3%; pseudo-clean opened all 57.9%, truly clean 33.2%, contaminated 83.9%, pseudo-wrong 66.0%; clean-parent pairs (n=928): A 43.8%, B 39.8%, C 64.1%
- corrected, tau_clean_prefix 1.767: real opened clean 65.3% / error 90.9%; pseudo-clean opened all 58.9%, truly clean 34.4%, contaminated 84.5%, pseudo-wrong 66.8%; clean-parent pairs (n=928): A 44.5%, B 40.8%, C 65.5%
  - corrected medians of max over GAP flags: truly clean prefixes 1.17, contaminated prefixes 3.41, clean-parent prefix A 1.56, B 1.22, C 2.28, real clean answers 2.28, real error answers 3.79; mean steps {'pseudo_prefix_all': 7.83466, 'pseudo_prefix_clean_parent': 8.309267, 'real_answers': 13.601886, 'real_clean_answers': 14.496829}
