# Offline check: TELE16 L-SML R0 + GAP vs SynCal on RLVR wrong answers (2026-12-13)

Requested by Omri 2026-12-13 ("כן" to the offline check). CPU only. No GPU, no RL. Arms: only the three below.

## Question
In RLVR the verifier gives the answer label. Thus no answer gate is necessary. Step detection runs only on wrong answers.
Is TELE16 L-SML R0 + GAP (method of record) a better step detector there than SynCal-simple? Does one global threshold,
tuned to detect wrong steps, help?

## Data
| Item | Value |
|---|---|
| Source | VPPO Stage A (PC hd_collection_data/vppo_first_error_v1 = Drive cluster_results/vppo_first_error_v1/) |
| Policy / telemetry | Qwen3-4B-Base rollouts, G=8, MATH lvl3-5; B-self telemetry (policy forward pass, gate 2e-6) |
| Population | verifier-wrong (math_verify), judged by main judge: 1379 answers, 276 questions, 8952 steps |
| Step labels | main judge error_steps (0-based): 3675 error steps (41% of steps; 2.7 per answer of 6.5) |
| First error | JUDGE_REFERENCE.json: 1360 answers; 19 wrong answers judged clean |

## Arms (how each one works)
| Arm | Step score | Native flag rule |
|---|---|---|
| TELE16 L-SML R0 + GAP | 16 telemetry channels, z-scored inside each answer (R0); L-SML weights (4 groups, label-free) give one score s1. This is SynCal head 1, recomputed with frozen run_any.py stage 3 | GAP: sort s1 inside the answer, cut at the largest gap, flag the top steps (at most ceil(n/2)) |
| SynCal-simple | G = position-corrected, rank-Gauss global score with L-SML weights (stage 3) | G > TAU = 1.6965 (TAU from synthetic V3/V4 pairs, no labels) |
| PRM@0.8 | 1 - reward of Qwen2.5-Math-PRM-7B | reward < 0.8 |

- SynCal native F1 here uses its ProcessBench-type rule (G > TAU), the same rule as the Stage A first-error output. The stored EVERY_WRONG flags (GAP and G > TAU) give F1 0.516 (perq_recal_v1).
- Reproduction check: recomputed GAP flags and G are identical to Stage A EVERY_WRONG_vppo_self.npz (max abs diff 0.0).
- CV global threshold: 5 folds by question (seed 20261213). On 4 folds, choose the threshold (201 score quantiles, plus no threshold) with the
  highest pooled step F1 for judged wrong steps. Apply it to the 5th fold. For L-SML + GAP the threshold applies inside the GAP flags
  (flag = GAP and s1 > t), so the method-of-record count stays.
- First error = first flagged step, -1 if no flag. Exact match vs judge first error (1,360 answers).
- CI: paired bootstrap by question, 2,000 draws (thresholds held fixed).

## Results
| Arm | Within-answer AUC (n=1286) | Within-question AUC (n=272) | F1 native | P / R native | F1 CV | P / R CV | First-error exact native | First-error exact CV | No-flag native |
|---|---|---|---|---|---|---|---|---|---|
| TELE16 L-SML R0 + GAP | 0.803 | 0.772 | 0.567 | 0.69 / 0.48 | 0.567 | 0.69 / 0.48 | 0.408 | 0.408 | 0.00 |
| SynCal-simple (B-self) | 0.809 | 0.791 | 0.614 | 0.74 / 0.52 | 0.680 | 0.60 / 0.79 | 0.410 | 0.424 | 0.20 |
| PRM@0.8 (reference) | 0.913 | 0.907 | 0.793 | 0.70 / 0.91 | 0.797 | 0.74 / 0.87 | 0.756 | 0.757 | 0.03 |

Differences [95% CI]:

| Metric | L-SML+GAP - SynCal | L-SML+GAP - PRM |
|---|---|---|
| auc_within_answer | -0.006 [-0.012, +0.000] | -0.110 [-0.124, -0.095] |
| f1_native | -0.047 [-0.066, -0.026] | -0.226 [-0.245, -0.206] |
| f1_cv | -0.114 [-0.132, -0.094] | -0.230 [-0.250, -0.209] |
| first_error_native | -0.002 [-0.030, +0.027] | -0.348 [-0.381, -0.315] |
| first_error_cv | -0.016 [-0.046, +0.015] | -0.349 [-0.382, -0.315] |

CV thresholds per fold: L-SML+GAP [-0.093, -inf, -0.093, -0.093, -0.093] (= GAP alone in effect);
SynCal [0.352, 0.183, -0.276, -0.232, 0.23] (all far below TAU 1.70); PRM [0.316, 0.293, 0.286, 0.285, 0.281] (reward < ~0.71).
In-sample (label-informed) best F1: L-SML+GAP 0.567, SynCal 0.685, PRM 0.799.

Sensitivity (7% reward-0-but-correct caveat): drop 22 answers judged clean or with final answer matching the reference.
Within-answer AUC / F1 native / F1 CV: TELE16 L-SML R0 + GAP 0.803 / 0.569 / 0.569; SynCal-simple (B-self) 0.809 / 0.615 / 0.683; PRM@0.8 (reference) 0.913 / 0.793 / 0.797. No change in the conclusions.

## Takeaways
- Ranking: L-SML R0 and SynCal rank steps the same (AUC 0.803 vs 0.809, CI touches 0). The extra parts of SynCal (position correction, rank-Gauss) add almost nothing to ranking.
- Flags: L-SML + GAP is worse than SynCal (F1 -0.05 native, -0.11 with CV threshold). Cause: in wrong RL answers, errors are dense (41% of steps, 2.7 per answer). GAP flags 1.9 steps per answer, so recall stops at 0.48. A threshold inside GAP can only remove flags, so CV picks no threshold.
- The global threshold helps SynCal (F1 0.61 -> 0.68): the CV threshold is much lower than the synthetic TAU (recall 0.52 -> 0.79, precision 0.75 -> 0.60, no-flag answers 20% -> 4%). This agrees with the Stage A diagnosis: TAU from synthetic errors is too high for natural errors.
- First error: no arm moves (0.41-0.42). The PRM stays far ahead on all metrics (AUC 0.91, F1 0.79-0.80, first error 0.76).
- Answer to Omri's claim 2: removing the answer gate is correct for RLVR, but the GAP count rule is the bottleneck on wrong answers. L-SML + GAP is not a better choice than SynCal here.

## Files
RESULTS.json, EVAL_ARRAYS.npz, fig1_metrics.png, fig2_precision_recall.png, scores.py (label-free, frozen stage 3), evaluate.py, plots.py.
