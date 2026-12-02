# Clean-host calibration of SynCal's step threshold (dev only, 2026-12-02)

**Question (Bracha, via Omri).** SynCal sets its step threshold tau by planting synthetic errors into real dev answers
(hosts). Hosts may already contain real errors, so the pseudo-clean side is contaminated. Before anyone builds a
label-free two-stage calibration, Omri asked: (a) did we ever calibrate on truly clean hosts; (b) is there any value
in it. Bracha's email itself is not in the repository; the only advisor-facing SynCal drafts here
(`results/ssl_step_threshold_v1/email_2026-11-22/EMAIL_DRAFT*.md`) predate her point.

Development evidence only: every dev label used here was inspected before (Steps 530-534). The clean-host arms are
oracle arms (they read dev labels to pick hosts), so they are an upper bound on what host cleaning can do. No test
label or test metric was touched.

## 1. History: was calibration on clean hosts ever tried?

Nobody ever calibrated on truly (oracle) clean hosts, and no host filter was ever adopted for the step threshold.
What was tried:
- **Rule C freeze, 2026-11-19** (`results/ssl_step_threshold_v1/dev_rule_agentS2/FROZEN.md`). Pairs come from every
  dev V3/V4 child, and FROZEN.md records the contamination as "known and accepted". The label-free variant B filter
  (parent's first GAP flag after k) was used only for the answer-gate rule B, which lost (PB 37.56). The post-evaluation
  diagnostics in `out/EVAL.json` measured contamination (48.3% PB / 48.8% PRMB; 32.5% / 15.6% after variant B) and the
  answer-score AUROC on uncontaminated pairs (.57). No tau was computed on uncontaminated pairs.
- **Step 530, 2026-11-22** (`results/pb_f1_search_v1/agents/agentP4/`). The pseudo-benchmark agent explored variant B
  for rule C's step tau without labels: PB tau .77 on 372 pairs, PRMB 1.96 on 2,540 pairs. It was not frozen: fewer
  than 400 pairs, and the agent warned that filters on the pipeline's own scores select quiet prefixes. Its labelled
  post-evaluation (`out/EVAL.json`) gave PB 39.31 F1, 4.96 below the label optimum, and PRMB 69.00. The same agent
  measured contamination by prefix length: 38.9% short vs 60.3% long (PB), and 34.9% vs 65.2% (PRMB). Its
  length-matched weights (V2) gave PB +0.46 [-1.02, +1.84] and PRMB -1.23. Agents P1 and P3 used variant-B-type filters
  only as contamination guards for location readouts.
- **Step 531, synthetic v2** (`results/synthetic_benchmark_v2/PLAN.md`). V6/V7/V8 were planted into nearly every dev answer
  (V6: 1,691 of 1,695 PB and 3,490 of 3,499 PRMB parents), and tau was re-derived on all V6+V7 prefix pairs. A label-free host filter (no Rule C kept flag
  before k) was used only for the location metric.
- **2026-11-28 plan** (`results/ssl_all16_calibration_plan_v1_2026-11-28/PROTOCOL_HE.md`, line 75). It states that the
  host is treated as clean for the synthetic label only and that this is not verified.
- **Steps 533-534** (Dec 1-2). All pairs were used, with no host filter.

Not tried before this study: calibration on oracle-clean hosts (clean prefix or clean answer), a random same-size
control, and host selection from stage-1 flags (the two-stage scheme).

## 2. Answer in plain words

Calibrating on clean hosts does not help, even with perfect (oracle) knowledge of which hosts are clean. On ProcessBench
it hurts: the clean-prefix threshold costs 3.5 F1 (original score) and 5.0 F1 (corrected score) in-sample, and 1.5 /
7.6 cross-fitted, and 49 or 50 of the 50 random same-size subsets do at least as well. On PRMBench the only gain
(+0.19, original score, in-sample) is matched by random subsets with the same prefix-length, subset and family mix
(-0.03 [-0.08, +0.03]), and it shrinks to +0.03 when cross-fitted. The room was small to begin with: the label-chosen
tau beats the all-pairs tau by +0.64 PB F1 in-sample and -0.41 cross-fitted for the original score; by +2.16 / +0.71
for the corrected score; and by at most +0.31 PRMScore.

**Over-opening of the corrected score (74.7% of PB dev answers).** Clean hosts make it worse: the clean-prefix tau
opens 81.6% in-sample and 83.3% cross-fitted, and the clean-answer tau opens 80.9%. So removing contamination does
not fix the over-opening. On PB, contaminated prefixes push tau up (their median maximum score is 2.70 against 0.63
for truly clean prefixes), toward the label optimum (1.60), which partly hides a second problem. That problem is the
prefix design: the pairs stop at step k, so the calibration rarely sees the later steps of an answer. Per step
position, PB's truly clean prefixes exceed tau about as often as real clean answers do (table below). But 63% of the
prefixes' GAP-flagged steps sit at positions 0-1, against 48% for real clean answers (mean length 4.6-4.9 vs 6.9
steps), and the corrected score exceeds tau about twice as often at steps 2 and later (43-55%) as at steps 0-1 (23%).
For PB pairs with a fully clean parent, the opened share goes from 34.1% on the re-processed prefix to 37.0% on the
real scores of steps 0..k, and to 48.9% on the full real answer: about 12 of the 15 points come from the steps after
k. The original score is flatter by position (26-36%), consistent with its smaller gap (33.4% -> 40.2% on the same
pairs). PRMBench shows the same jump after k (corrected: 39.8% -> 64.1%), but there the prefixes also exceed tau less
often than real clean answers at the same early positions (15% vs 30% at steps 0-1), so the position mix is not the
whole story on PRMBench.

**Implication for the two-stage scheme.** The label-free rules do find cleaner hosts: 67-81% truly clean on PB and
58-84% on PRMB, against 52% / 51% for all pairs. But even perfect host cleaning (the oracle arms) loses or ties on PB,
so a better host filter alone cannot be expected to help with the current prefix design. The first feasibility look at
rule (i) points the same way: PB -3.31 (original) and -8.72 (corrected) in-sample, -1.19 / -11.96 cross-fitted, and
PRMB within 0.11 of `all`. Host cleaning may matter only in a design that also covers the later steps, where
contamination is much larger. Step 530 (original score) tried such designs without host cleaning: full-answer pairs
gave PB 43.11 and PRMB 65.83 against 43.64 / 68.91, with 64.6% / 86.6% of parents wrong, and length-matched weights
gave PB +0.46 [-1.02, +1.84] and PRMB -1.23 (`results/pb_f1_search_v1/agents/agentP4/out/EVAL.json`,
`out/eval_log.txt`). Late-step coverage combined with host cleaning was not tested here.

Value criterion (PROTOCOL.md): the clean arm must beat `all` with a paired CI, score above the 95th percentile of the
random draws, and beat the arm at the median random tau with a paired CI. Verdict: no value. None of the 16 clean-arm
results (2 arms x 2 benchmarks x 2 scores x 2 modes) is above the random 95th percentile, so Omri's looser reading (a
mostly positive CI counts) gives the same verdict. The closest: PB original clean_answer in-sample +0.12 [+0.00,
+0.32] (43.76 vs random p95 43.84); PRMB original clean_prefix in-sample +0.19 [+0.07, +0.32] (69.10 vs 69.15); PRMB
corrected clean_prefix cross-fitted +0.10 [-0.08, +0.29] (69.04 vs 69.09; -0.00 in-sample). The clean_answer arm (748
/ 928 pairs) is compared with the larger clean-prefix-size random draws, whose narrower spread makes this test, if
anything, easier for it.

## 3. Method (details in PROTOCOL.md, written before any labelled number of these arms)

- The pairs, scores, GAP flags and calibration procedures are the archived ones. Original score: one calibration.
  Corrected score: the Dec 2 median of 200 parent-bootstrap calibrations. Vectorized code reproduces the archived
  `calibrate` exactly on 7 cases per score and benchmark (`GATES.json`).
- Gates (all PASS, `GATES.json`):
  - tau_all = 1.4023637527655426 / 2.035306788637433 (original) and 1.1048307857604516 / 1.8091975308112014
    (corrected; FREEZE.json), with differences of exactly 0;
  - real flags equal the frozen `syncal_frozen` / `corrected_global_recalibrated`;
  - SynCal 43.6362 / 68.9099, and 1,266 opened PB answers for the corrected score;
  - contamination 48.32% / 48.82%, and 32.53% / 15.55% after variant B;
  - beta-grid ceiling 44.0931 (beta .46) / 69.1908 (beta .51).
- Oracle hosts. clean_prefix: the parent's steps 0..k are error-free (PB 1,091 of 2,111 pairs; PRMB 3,535 of 6,907).
  clean_answer: the parent answer is error-free (PB 748; PRMB 928).
- Random controls: 50 uniform same-size draws, plus 50 draws matched on (family, PB subset, min(k, 12)).
- Ceiling: the exact label-optimal tau over all distinct GAP-flagged score values.
- Paired 95% CIs: question-group bootstrap (2,000 draws, seed 20261118) against the `all` arm of the same mode.
- Cross-fit: 2 folds of question groups. tau comes from the pairs whose parent is in one fold and is applied to the
  other fold's answers. Random draws per fold use seeds 20261202 + 1000 + d.
- The rule (i) cross-fit is nested: stage 1 is also calibrated on the calibration fold only.
- The position table was added after the results were seen (explanatory only).
- Independent spot check, by a separate code path from the raw npz files: PB original clean_prefix gives 1,091 pairs,
  tau 0.8976, F1 40.12 and 76.7% opened.

## 4. Tables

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

#### Score by step position at GAP-flagged steps (added after seeing the results; explanatory)

| benchmark, score | position bin | real clean answers: GAP-flagged steps, share > tau_all | truly clean prefixes: GAP-flagged steps, share > tau_all |
|---|---|---|---|
| processbench, original (tau_all 1.402) | 0-1 | 583, 25.6% | 1070, 27.4% |
| processbench, original (tau_all 1.402) | 2-3 | 312, 35.9% | 383, 37.9% |
| processbench, original (tau_all 1.402) | 4-5 | 177, 32.2% | 159, 33.3% |
| processbench, original (tau_all 1.402) | 6-8 | 87, 33.3% | 61, 29.5% |
| processbench, original (tau_all 1.402) | 9-end | 54, 27.8% | 21, 23.8% |
| processbench, corrected (tau_all 1.105) | 0-1 | 583, 23.3% | 1070, 20.5% |
| processbench, corrected (tau_all 1.105) | 2-3 | 312, 43.3% | 383, 42.8% |
| processbench, corrected (tau_all 1.105) | 4-5 | 177, 48.6% | 159, 52.2% |
| processbench, corrected (tau_all 1.105) | 6-8 | 87, 55.2% | 61, 50.8% |
| processbench, corrected (tau_all 1.105) | 9-end | 54, 50.0% | 21, 47.6% |
| prmbench, original (tau_all 2.035) | 0-1 | 262, 27.5% | 2851, 15.7% |
| prmbench, original (tau_all 2.035) | 2-3 | 216, 29.2% | 1783, 20.2% |
| prmbench, original (tau_all 2.035) | 4-5 | 139, 29.5% | 633, 24.6% |
| prmbench, original (tau_all 2.035) | 6-8 | 185, 41.1% | 529, 39.3% |
| prmbench, original (tau_all 2.035) | 9-end | 376, 57.4% | 534, 53.6% |
| prmbench, corrected (tau_all 1.809) | 0-1 | 262, 29.8% | 2851, 15.2% |
| prmbench, corrected (tau_all 1.809) | 2-3 | 216, 36.6% | 1783, 24.4% |
| prmbench, corrected (tau_all 1.809) | 4-5 | 139, 41.7% | 633, 34.4% |
| prmbench, corrected (tau_all 1.809) | 6-8 | 185, 50.8% | 529, 52.6% |
| prmbench, corrected (tau_all 1.809) | 9-end | 376, 70.5% | 534, 67.6% |

## 5. Caveats

- Development evidence on already-inspected dev data; the clean-host arms read dev labels to pick hosts. Nothing here
  is a candidate. The test side was not touched.
- The random same-size control removes "fewer pairs"; the matched control also removes the length / subset / family
  mix. On PB the clean-prefix loss survives both (in-sample vs the matched control: -3.63 original, -3.71 corrected).
- The cross-fitted `all` arm differs from in-sample (PB corrected 44.81 vs 43.77) because each fold gets its own tau;
  cross-fitted deltas use the cross-fitted `all` arm.
- Bracha's email is not in the repository, so her wording is not quoted.

## 6. Files

- `PROTOCOL.md`: the pre-declared design.
- `lib.py`: loaders, the vectorized calibration and the metrics.
- `run.py`: `gates` and `study`.
- `tables.py`: renders the tables from RESULT.json.
- `GATES.json`: the reproduction gates.
- `RESULT.json`: every arm, random draw, rule and diagnostic.
- `logs/gates.log`, `logs/study.log`, `logs/tables.md`.

Run: `.venv/bin/python -B results/ssl_clean_host_calibration_v1_2026-12-02/run.py gates`, then `... run.py study`
(about 75 s plus 120 s on CPU).

