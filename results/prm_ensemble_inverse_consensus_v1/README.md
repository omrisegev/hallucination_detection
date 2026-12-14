# PRM ensemble (L-SML over 4 PRMs) and the inverse-consensus reward idea (2026-12-14)

Requested by Omri 2026-12-13 ("כן" to two offline CPU checks). CPU only. No GPU, no judge runs, no extra arms.
PRMs: Qwen2.5-Math-PRM-7B, Qwen2.5-Math-PRM-72B, PURE, RLHFlow. Math-Shepherd is excluded. No telemetry.

## Algorithms (from zero)

**SML (Parisi et al. 2014).** We have m scorers and no labels. If the scorers make independent errors given the
true label (conditional independence, CI), the off-diagonal part of their covariance matrix is rank 1:
C_ij = v_i v_j, and v_i grows with the accuracy of scorer i. The leading eigenvector gives the weights.
Fused score = weighted sum of the z-scored scorers.

**L-SML (Jaffe et al. 2016).** When some scorers are dependent, L-SML first finds groups of dependent scorers
(spectral grouping of the covariance, residual rule), fuses inside each group with SML, then fuses the group
scores with SML again. Code: `fusion_utils.lsml_continuous` (repo snapshot, unchanged).

**Views here.** One view per PRM: the step error logit, logit(1 - reward), z-scored over all steps.
Orientation is fixed by meaning (higher = more likely an error). No label enters any fit or threshold.

**Ensemble threshold (label-free).** Quota rule: flag the same share of steps as the 4 PRMs flag on average with
their own rule (reward < 0.5). ProcessBench prediction = first flagged step, -1 if no flag.

## Check 1: ProcessBench (3,400 answers, 25,697 steps)

Data: frozen cells `results/pb_first_error_rule_v1/cells/PB_<prm>.npz` (branch claude/pb-first-error-rule-2026-11-10).
Parity: the single-PRM F1 values reproduce the 2026-11-10 table exactly (72.94 / 78.20 / 52.58 / 29.16).

Metrics (PB within-answer AUC over all steps is not valid, steps after the first error have no label):
- First-error AUC: positives = gold first-error steps; negatives = steps before the first error and all steps of
  correct answers; steps after the first error are left out.
- SLA (Mind the Gap): exact first-error match on erroneous answers; predict the first flag, else the argmax step.
- Answer AUC: answer score = max step score.

| Arm | PB F1 | SLA (MtG) | First-error AUC | Within-answer first-error AUC | Answer AUC |
|---|---|---|---|---|---|
| Qwen-PRM-72B | **78.20** | **73.91** | **0.970** | **0.951** | **0.964** |
| Qwen-PRM-7B | 72.94 | 69.54 | 0.954 | 0.936 | 0.944 |
| L-SML(4) | 71.90 | 69.20 | 0.955 | 0.942 | 0.949 |
| Mean-z(4) (equal weights) | 71.91 | 68.77 | 0.953 | 0.930 | 0.949 |
| PURE | 52.58 | 47.97 | 0.879 | 0.926 | 0.860 |
| RLHFlow | 29.16 | 28.52 | 0.691 | 0.379 | 0.781 |

Paired answer bootstrap (500 draws), L-SML(4) minus:
| | PB F1 | SLA (MtG) | Answer AUC |
|---|---|---|---|
| Qwen-PRM-72B | -6.3 [-8.1, -4.5] | -4.7 [-6.9, -2.8] | -0.015 [-0.022, -0.010] |
| Qwen-PRM-7B | -1.1 [-2.5, +0.4] | -0.4 [-2.0, +1.3] | +0.005 [0.000, +0.011] |
| Mean-z(4) | 0.0 [-0.9, +1.0] | +0.4 [-0.6, +1.5] | 0.000 [-0.002, +0.002] |

Answer-level L-SML (views = max step logit per answer): AUC 0.950; mean-z 0.956; still below PRM-72B 0.964.

### SML diagnostics (step level, label-free)
| Item | Value |
|---|---|
| Eigenvalues of the 4x4 correlation | 2.55, 0.91, 0.35, 0.19 (first = 64% of the trace) |
| Leading eigenvector (7B, 72B, PURE, RLH) | 0.58, 0.57, 0.44, 0.38 |
| Rank-1 off-diagonal loadings | 0.94, 0.91, 0.56, 0.45 (SML ranks 7B above 72B) |
| L-SML groups | K = 2: {7B, 72B, RLHFlow}, {PURE} |
| Effective weights of the fused score (7B, 72B, PURE, RLH) | 0.23, 0.23, 0.37, 0.18 |

CI check (uses gold labels, diagnosis only). Correlation inside one class:
| Pair | Clean steps | First-error steps |
|---|---|---|
| 7B-72B | 0.73 | 0.68 |
| 7B-RLH | 0.49 | 0.27 |
| 72B-RLH | 0.51 | 0.28 |
| 7B-PURE | 0.33 | 0.63 |
| PURE-RLH | -0.09 | 0.18 |

Takeaways:
- CI is violated, as expected: 7B and 72B correlate 0.73 inside clean steps (CI needs 0).
- SML reads this shared error as accuracy. It cannot separate 7B from 72B, so 72B (the best scorer) gets the same
  weight as 7B. L-SML puts PURE alone in a group, and the equal cross-group weights give PURE the largest weight (0.37).
- Result: the ensemble = Qwen-PRM-7B level. It loses to PRM-72B on every metric (F1 -6.3). It is not better than the
  equal-weight mean.

## Check 1b (optional): PRMBench (6,969 answers, 94,203 steps, full step labels)
Data: PC hd_collection_data/prmbench/ABL5_SCORES_<prm>.npz. Parity: native PRMScore 65.49 / 68.18 / 65.31 / 54.43
reproduces the known values (7B 65.5, 72B 68.2, PURE 65.3, RLH 54.4).

| Arm | PRMScore native / quota | PRMScore Q80 | Step AUC | Answer AUC |
|---|---|---|---|---|
| Qwen-PRM-72B | **68.18** | 65.95 | 0.791 | **0.841** |
| Qwen-PRM-7B | 65.49 | 65.70 | 0.803 | 0.822 |
| L-SML(4) | 67.85 | **66.80** | **0.815** | 0.839 |
| Mean-z(4) | 67.90 | 66.60 | 0.809 | 0.837 |
| PURE | 65.31 | 63.27 | 0.784 | 0.694 |
| RLHFlow | 54.43 | 56.46 | 0.633 | 0.637 |

- L-SML(4) - 72B PRMScore: -0.34 [-0.68, +0.01]. L-SML(4) - 7B: +2.36 [+2.04, +2.70].
- Step AUC L-SML(4) - best single (7B): +0.012 [+0.010, +0.014].
- Same groups as PB (K = 2, PURE alone), same CI violation (7B-72B 0.52 inside valid steps, 0.72 inside error steps).
- On PRMBench the 4 PRMs are more equal, and the ensemble ranks steps a little better than any one PRM, but the
  PRMScore only ties PRM-72B.

**Earlier PRMBench voters run (AIRCC 287340-287361 + analysis job 287942, 2026-10-18, branch
claude/voters-analysis-2026-10-18, results/prm_voters_prmbench_v1/):** recorded as NO-GO. 5 PRMs (Math-Shepherd
included) L-SML Q80 65.80 vs PRM-72B 68.68, -2.88 [-3.28, -2.48]; all 8 voters (with judges and 72B critic, 4,648
rows) -2.92. With Math-Shepherd out (this check) the gap closes to -0.3, but the ensemble still does not beat PRM-72B.

## Check 2: inverse-consensus reward (VPPO Stage A)

Idea: among verifier-correct answers, give a larger reward to answers that the ensemble scores low (rare solutions).
Risk: a low score can also mean wrong steps with a lucky final answer.

Data: Stage A (Qwen3-4B-Base rollouts, MATH lvl 3-5). The main judge (Opus) labelled every step of 204
verifier-correct answers (50 random questions, all their parsed correct rollouts). Only Qwen2.5-Math-PRM-7B scored
Stage A, so the "ensemble" here is PRM-7B alone.

| Item | Value |
|---|---|
| Verifier-correct, judged | 204 answers, 50 questions, 1,057 steps |
| With >= 1 judge-flagged wrong step | 42 (21%); 64 wrong steps; types: calculation 19, concept 8, unjustified claim 7, logic 5, misread 3 |
| AUC: low min-reward predicts "flawed" (pooled) | 0.93 [0.88, 0.97] |
| Same, within question (87 flawed-clean pairs, 18 questions) | 0.93 [0.79, 0.99] |
| Spearman(min reward, number of wrong steps) | -0.61 [-0.70, -0.49] |
| PRM@0.8 flags | 93% of flawed vs 19% of clean correct answers |

| Third of min reward | n | % flawed | Wrong steps / answer |
|---|---|---|---|
| lowest (0.00-0.77) | 68 | 57% | 0.90 |
| middle (0.77-0.97) | 63 | 3% | 0.03 |
| highest (0.97-1.00) | 73 | 1% | 0.01 |

Simulated reward: inside each question, bonus grows linearly with the inverse rank of the PRM score (mean bonus 1).
Flawed answers get 1.27x [1.17, 1.41] their fair share of the bonus.

Takeaways:
- On this data a low PRM score on a correct answer mostly means flawed reasoning, not an original solution.
  The lowest third is 57% flawed; the other two thirds are almost all clean.
- An inverse-consensus reward would push the policy toward lucky-but-wrong reasoning.
- The 29 clean answers in the lowest third are the candidates for "original". We cannot tell them from the flawed
  ones with the PRM score alone.
- Limits: n = 204 (42 flawed); one PRM, not an ensemble; the judge can also be biased against unusual solutions.
- Cheapest way to test a real ensemble: score the 2,099 Stage A answers with PRM-72B, PURE and RLHFlow (inference only,
  about 1-2 GPU-h on AIRCC). Needs Omri's OK. No new judge labels are needed for the 204 correct answers.

## Files
- scripts/check1_pb_prm_lsml.py, scripts/check1b_prmbench_prm_lsml.py, scripts/check2_inverse_consensus.py, scripts/plots.py
- lib/fusion_utils_snapshot.py, lib/prmbench_eval_snapshot.py (unchanged repo snapshots)
- out_check1/RESULTS.json, out_check1/RESULTS_PRMBENCH.json, out_check1/SCORES.npz, out_check2/RESULTS.json, out_check2/ROWS.npz
- fig/01-04 PNG

## Check 3 (Omri 2026-12-14): 3 PRMs (72B, PURE, RLHFlow) + TELE16 of each PRM's own backbone

Views (51): z-scored logit(1 - reward) of each PRM + the 16 stored N16 channels of each backbone (answer-z, pipeline
orientation = TELE16 R0 input; PRMBench has only this form). Quota rule = mean native flag rate of the 3 PRMs.

| Arm | PB F1 | PB SLA (MtG) | PB first-error AUC | PB answer AUC | PRMBench PRMScore | PRMBench step AUC | PRMBench answer AUC |
|---|---|---|---|---|---|---|---|
| Qwen-PRM-72B | **78.20** | **73.91** | **0.970** | **0.964** | **68.18** | **0.791** | **0.841** |
| PURE | 52.58 | 47.97 | 0.879 | 0.860 | 65.31 | 0.784 | 0.694 |
| RLHFlow | 29.16 | 28.52 | 0.691 | 0.781 | 54.43 | 0.633 | 0.637 |
| L-SML(3 PRMs) | 63.74 | 59.88 | 0.924 | 0.924 | 66.60 | 0.783 | 0.796 |
| L-SML(3 PRMs + 48 tele) | 25.39 | 45.59 | 0.784 | 0.506 | 67.13 | 0.775 | 0.673 |

Bootstrap (PB 500, PRMBench 1,000 answer draws):
- PB F1: 51 views - 72B -52.9 [-55.5, -50.2]; 51 views - 3 PRMs -38.4 [-41.4, -35.5]; 3 PRMs - 72B -14.4 [-16.1, -12.6].
- PRMBench PRMScore: 51 views - 72B -1.06 [-1.64, -0.46]; 51 views - 3 PRMs +0.52 [-0.05, +1.09]; 3 PRMs - 72B -1.57 [-1.94, -1.18].

Diagnostics:
- L-SML(3 PRMs): K = 2, groups {72B, PURE}, {RLHFlow}. With 2 groups the cross-group SML has only 2 views, so it
  gives equal weights: RLHFlow (the weakest) gets 0.41 of the weight, 72B 0.29.
- L-SML(51): K = 6 (PB) / 8 (PRMBench). The groups follow the channel type, not the backbone: the same channel from
  the 3 backbones falls in one group. The 3 PRM views together get only 5% (PB) / 6% (PRMBench) of the weight.
- The answer-z telemetry has no answer-level signal (PB answer AUC 0.51), so the 51-view score loses the answer gate.

Takeaways:
- 48 telemetry views outvote 3 PRM views. The ensemble becomes a telemetry score: PB F1 collapses to 25.
- On PRMBench the telemetry adds a little to the 3-PRM ensemble (+0.5, CI touches 0) but stays below PRM-72B (-1.1).
- Possible next design (not run): fuse inside each backbone first (PRM + its TELE16 = one view, as CHAIN/PRMG does),
  then L-SML over the 3 backbone views; or use the global G16 form on PB.
