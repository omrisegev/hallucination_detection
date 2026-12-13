# Addendum (2026-12-13): extra arm TELE16 L-SML R0 + global threshold, no GAP

Approved by Omri 2026-12-13 ("כן" to the coordinator question). Same data, folds (seed 20261213), CV rule and bootstrap as RESULTS.md.
Code: evaluate_v2.py, plots_v2.py. Outputs: RESULTS_v2.json, EVAL_ARRAYS_v2.npz, fig1_metrics_v2.png, fig2_precision_recall_v2.png.

## The arm
- Score: s1, the same TELE16 L-SML R0 score as the L-SML + GAP arm (sum of L-SML-weighted, answer-z channels).
- Flags: s1 > t. There is no GAP count, so the number of flags per answer is free.
- Native reference: t = 0 (step above its answer mean; label-free). CV: t chosen on 4 folds for best step F1, applied to the 5th.
- CV thresholds per fold: -0.636, -0.635, -1.215, -1.025, -0.321.

## Results (1,379 wrong answers; 1,360 with a judged first error)
| Arm | AUC within answer | F1 native (P / R) | F1 CV (P / R) | First-error exact native / CV |
|---|---|---|---|---|
| L-SML R0 + GAP | 0.803 | 0.567 (0.69 / 0.48) | 0.567 (0.69 / 0.48) | 0.408 / 0.408 |
| L-SML R0 + threshold, no GAP | 0.803 | 0.646 (0.59 / 0.71) | 0.648 (0.54 / 0.81) | 0.434 / 0.414 |
| SynCal-simple | 0.809 | 0.614 (0.74 / 0.52) | 0.680 (0.60 / 0.79) | 0.410 / 0.424 |
| PRM@0.8 | 0.913 | 0.793 (0.70 / 0.91) | 0.797 (0.74 / 0.87) | 0.756 / 0.757 |

Differences [95% CI], paired bootstrap by question:
| Contrast | F1 native | F1 CV | First error native | First error CV |
|---|---|---|---|---|
| no-GAP - L-SML+GAP | +0.079 [+0.064, +0.094] | +0.081 [+0.061, +0.100] | +0.026 [-0.003, +0.055] | +0.006 [-0.028, +0.038] |
| no-GAP - SynCal | +0.032 [+0.016, +0.048] | -0.032 [-0.045, -0.020] | +0.024 [-0.004, +0.053] | -0.010 [-0.037, +0.016] |
| no-GAP - PRM | -0.147 [-0.160, -0.132] | -0.149 [-0.163, -0.134] | -0.322 [-0.357, -0.289] | -0.343 [-0.378, -0.310] |

Sensitivity (drop 22 clean-like answers): no-GAP AUC 0.803, F1 native 0.649, F1 CV 0.652.

## Takeaways
- Removing GAP fixes the recall cap: F1 +0.08 vs L-SML + GAP (CI above 0). On RL wrong answers the GAP count is the wrong count.
- With a tuned (CV) threshold, SynCal is still better than L-SML R0 by 0.03 F1. Within-answer AUC is the same, but at a global threshold SynCal's global score (rank-Gauss, position correction) has better precision at the same recall (fig 2). The R0 score has no answer-level part: it flags the same share of steps in every answer.
- With label-free defaults only, L-SML R0 with t = 0 (F1 0.646) beats SynCal with synthetic TAU (0.614). This default is not tuned, but it shows that the synthetic TAU is the weak part of SynCal on natural errors.
- First error does not change for any telemetry arm (0.41-0.43). The PRM stays far ahead.
