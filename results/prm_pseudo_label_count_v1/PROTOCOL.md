# C4U-rank+PRMnoise-count-v1: protocol (fixed before any real-data score is read)

**Recipe id.** `C4U-rank+PRMnoise-count-v1`. This is a new readout on top of frozen C4.U. C4.U itself, its inputs and
its rank are not changed.

**Plan.** Approved by Omri on 2026-11-09 (`~/.claude/plans/cosmic-dancing-ocean.md`). The reasoning behind it is in
`docs/experiments/PRM_PSEUDO_LABEL_COUNT_PLAN.md`.

**Scope.**
- 12 cells: {PRMBench, ProcessBench, Hard2Verify} x {Qwen-PRM-7B, Qwen-PRM-72B, PURE, RLHFlow}.
- One PRM per cell. CPU only; no new inference.
- Labels are read only in Stage C and only to score.
- Every number is development evidence on data that has already been inspected.

## 1. Data per cell (`cells.py`)

- **Step-level inputs:**
  - p_i: the PRM error probability. PRMBench and ProcessBench: 1 - reward. Hard2Verify: `PRMPROB`.
  - V_i = 1[p_i > .5]: the PRM vote. It equals the PRM's native flag except at a few exact ties.
  - X: the 16 global channels G16 (rank -> normal over the cell), standardized over the cell. No per-answer z.
  - r_i: the frozen C4.U rank, from `frozen_c4u/c4u.py:c4u`.
- **Question group per answer** (used for the folds and the bootstrap):
  - PRMBench: `c.groups` (source group).
  - Hard2Verify: `c.groups` (problem).
  - ProcessBench: `PB.clusters(uids)`.
- **Folds:** 5 folds over groups, seed 0 (`estimators.group_folds`).

## 2. Model and learned terms (`estimators.py`)

Assumption A: given the true step label Y, the PRM vote and the telemetry are independent, and each depends on Y only
through class-conditional rates.

Two limitations, stated before any data:
- **Error types (REVIEW_1 #1).** If the PRM catches some error types and misses others, and the telemetry sees those
  types differently, HW and CONF can be biased the same way. The label-free rules may then pass. The truth validity
  check in section 5 is the guard: it can only veto a cell.
- **CONF purity.** CONF assumes the confident sets are pure, i.e. confident PRM votes are almost always right. CONF psi
  and eta are clipped to [0, 1].

| term | definition | fitted on |
|---|---|---|
| w, c | s_i = sigma(w'x_i + c), L2 logistic regression, C = 1 | the other folds' confident steps (p < .05 or p > .95), label V; telemetry only |
| g | g(s) = P(V = 1 \| s), isotonic increasing | the other folds' steps |
| psi, eta (HW) | Hui-Walter latent-class maximum likelihood, tests V and D = 1[s > t], 3 strata = thirds of relative position (i + .5) / n_a; t = quantile(s, 1 - r_V) | all steps of the cell, unlabeled; 20 EM starts; psi + eta > 1 fixes the label switch |
| b, psi, eta (CONF) | f1, f0 = histograms (clip(smaller confident class // 20, 5, 40) quantile bins) of logit s on confident V = 1 / V = 0 steps; b by EM over the mixture weight (Saerens 2002); then E[V \| s] = (1 - eta) + (psi + eta - 1) w(s), solved by least squares | all steps |
| ANCHOR | m = mean g on the lowest 1% of s, M = mean g on the highest 1%; b in [(r_V - m) / (1 - m), r_V / M] | interval only |
| pi_i | (g(s_i) - (1 - eta)) / (psi + eta - 1), clipped to [.001, .999] | derived |
| q_i | pi L1 / (pi L1 + (1 - pi) L0), with L1 = psi^V (1 - psi)^(1 - V) and L0 = (1 - eta)^V eta^(1 - V) | derived |
| k_a | round(sum over the answer of q_i), clipped to [0, n_a] | derived |
| beta, s^2 (arm A) | K~_a = (m_a - (1 - eta) n_a) / (psi + eta - 1); K^_a = exp(beta' z_a), Poisson GLM (alpha = 1) on target clip(K~, 0, n), out-of-fold; z_a = mean and max of each channel, plus log n_a; K* = precision-weighted K~ and K^ | other folds' answers |

## 3. Arms (Stage C)

**Readout of every count arm:**
- Flags = the k_a highest steps of the answer by C4.U rank.
- PRMBench and Hard2Verify are scored by the official evaluator. Hard2Verify uses its 177 evaluated answers.
- ProcessBench: the first flagged step; "no error" when k_a = 0.

| arm | count k_a |
|---|---|
| **NC-HW** (primary) | round(sum q), with psi, eta from HW |
| NC-CONF | round(sum q), with psi, eta from CONF |
| A-EB | round(K*_a), with psi, eta from HW |
| PRM-raw (control) | sum of V_i, uncorrected |
| CONST (control) | round(b_HW * mean n_a), the same for every answer |
| A-SHUF (control) | A-EB with K~ permuted across the training answers (seed 0) |
| ORACLE (labelled ceiling) | the true number of errors on scored steps. ProcessBench: the true answer gate with C4.U's count max(1, k_C4U) (Step 524 form) |

**References:**
- PRM native.
- Frozen C4.U: its own k and flags.
- The Step 527 mixture `AB.em(p, X_answerz)`: flags q > .5; on ProcessBench, the first step with q > .5.

## 4. Stage B: label-free diagnostics (no score, no truth)

For each cell, compute HW, CONF and ANCHOR. Add a 200-draw question-group bootstrap of HW and CONF, with s and g held
fixed.

**Stop rules.** A cell enters Stage C only if all of them hold:
- **S1** |psi_HW - psi_CONF| <= .10 and |eta_HW - eta_CONF| <= .10.
- **S2** The range of b_HW over D thresholds at the s-quantiles .7 / .8 / .9 is <= max(.03, 4 x the bootstrap sd of
  b_HW). The range of b_CONF over the confident cutoffs (.05, .95) / (.10, .90) / (.20, .80) is <= max(.03, 4 x the
  bootstrap sd of b_CONF).
- **S3** The HW maximum absolute residual (cell probability) is <= .005.
- **S4** psi_HW + eta_HW - 1 >= .2.
- **S5** b_HW lies in the ANCHOR interval.
- **S6** The width of the 95% bootstrap interval of b_HW is <= .05.

Also: the student's confident set needs >= 30 steps of each vote class in every training set, else the cell fails.
The rules are implemented once, in `estimators.stop_rules` / `estimators.diagnose`, and are shared by the tests and
`stage0.py`.

**Hard2Verify cells are expected to fail Stage B** (about 1,700 steps; REVIEW_1 #4). Such a failure says nothing about
the method.

## 5. Stage C: scores

**Parity gates.** If any fails, the run stops.
- PRMBench / Hard2Verify: C4.U and PRM native `official` equal `c4u_external_v1/FIXED.json` within 1e-9.
- ProcessBench: PRM native and C4.U own-count `avg_f1` equal `c4u_processbench_v1/RESULTS.json`.

**Metrics.**
- PRMScore (official) and its categories; within-AUC (C4.U's rank, unchanged).
- Count MAE against the true count, on scored steps of evaluated answers.
- Share of evaluated answers with no flag on scored steps, against the truth.
- ProcessBench: average F1, accuracy on erroneous / correct answers, share "no error" (truth 34.7%), and where the
  prediction lands.

**Paired bootstrap** on the same draws for every arm:
- PRMBench and Hard2Verify: `E.boot_weights` (2,000 draws) with `RX.S8.boot`.
- ProcessBench: `PB.boot` (1,000 draws).
- In these bootstraps the out-of-fold predictions and psi, eta are frozen.
- **Refit bootstrap** (`stage1.refit_boot`, 200 draws on the same `E.boot_weights` rows; REVIEW_1 #6): each draw refits
  HW with a warm start and recomputes q, k and the flags of NC-HW and A-EB. The student s, g and K^ stay fixed.

**Contrasts:**
- NC-HW, NC-CONF, A-EB, PRM-raw and CONST against C4.U.
- NC-HW and A-EB against PRM native.
- NC-HW against CONST and against PRM-raw.
- A-EB against A-SHUF.

**Truth validity check** (after scoring; it can only veto):
- |b_HW - b_true| <= .03 and |psi_HW - psi_true| <= .10.
- b_true and psi_true are computed on scored steps of evaluated answers.
- On ProcessBench only psi is checked: its b on labelled steps is not the cell's b.

**Adoption rule (PRMBench).**
- **Metric:** the official PRMScore. **Interval:** the refit bootstrap of (arm - C4.U).
- **Which cells count:** a PRM counts toward "3 of 4" only if its cell passed Stage B and the truth check. A cell that
  failed either counts as not passing.
- **The arm is adopted if all of these hold:**
  - the refit CI lower bound is > 0 in at least 3 of 4 PRMs;
  - no PRM has a refit CI upper bound < 0;
  - its point estimate beats CONST in at least 3 of 4;
  - for A-EB, its point estimate also beats A-SHUF in at least 3 of 4.
- **Priority:** NC-HW is primary. A-EB is reported as the result only if NC-HW is not adopted.
- If neither arm is adopted: `NEGATIVE_RESULT.md`. A gain only on Hard2Verify or ProcessBench is reported as a
  benchmark-specific result.

**ProcessBench diagnostic arm** "NC-HW gate + C4.U count" (REVIEW_1 #9): k = 0 if k_NC-HW = 0, else max(1, k_C4.U).
It separates the "no error" decision from the location.

**Cells that failed Stage B** are not scored for the adoption rule. Their arms are computed only as a labelled
"failed diagnostics" appendix, so the diagnostics themselves can be checked.

## 6. Stage D: limited data

1. For fractions .10 / .25 / .50, with seeds 0-4, sample that share of question groups.
2. Fit everything learned on the sampled answers only: w, g, HW, CONF and beta. The folds stay the same.
3. Score all answers.
4. **The claim holds** if, at .25, the mean NC-HW score lies inside the 95% bootstrap interval of the full-data NC-HW
   score in at least 3 of 4 PRMs (PRMBench primary; the other benchmarks reported).

## 7. Synthetic validation (`test_estimators.py`, 11 tests; ~75k steps per world, 4 worlds per kind)

**Valid worlds (assumption A holds).**
- Every one of the 4 worlds passes the full battery S1-S6 and the truth check.
- Over 16 extra seeds HW shows no detectable bias: psi +.008 +- .008, b -.001 +- .003.
- The per-world spread is large: sd of psi .033, sd of b .012.
- The cell count inherits this. The sum of q is off by -12% to +6% per world, so a single cell's count is precise only
  to about +-10-15%.
- Var(K~ - K) matches its formula: 1.704 empirical against 1.662.

**Violated worlds.** Stage B FAILS in all 4 worlds of every kind.

| kind | HW psi bias | HW b bias | rules that fired |
|---|---|---|---|
| shared mistakes (dep) | +.34 | -.044 | S1, S5 (and S2) |
| sensitivity rising with position (possens) | +.29 | -.05 | S1, S3, S5 |
| error types (subtype, this test's form) | -.35 | +.38 to +.44 | S1, S4, S6 |

- The reviewer's subtype worlds (REVIEW_1 #1) can pass S1-S5. They are left to the truth check.
- S3 alone is not a dependence detector.

**Hard2Verify size (190 answers).** The student fails its minimum in 3 of 3 worlds.

## 8. Amendments to the approved plan (made before any real-data score was read)

- **HW fit rule.** It is a residual size (S3), not a goodness-of-fit p >= .01. With 94k PRMBench steps a p-value
  rejects even trivial misfit. G^2 and p are still reported.
- **S6 added.** The synthetic spread of HW (above) showed that one cell's estimate can be off by 2 standard
  deviations.
- **CONF psi, eta.** First written as w-weighted vote shares. The synthetic test showed this is biased (psi -.37),
  because E[w V] != P(Y = 1, V = 1) when V is informative. It is replaced by the regression form above.
- **Spectral cross-check dropped.** `spectral_binary` needs at least 3 conditionally independent views, and only V
  and D are available without reusing C4.U's own groups.
- **ProcessBench ORACLE.** It is the true answer gate, because ProcessBench gives no true error count.
- **REVIEW_1 (design review).** It led to the changes above: S2 cutoffs and tolerance, adaptive CONF bins, the K~
  variance, the refit bootstrap, the truth check, a precise adoption rule, the ProcessBench gate arm, the Hard2Verify
  expectation and per-world tests. See `REVIEW_1.md` "Resolution".
- **Frozen from here.** After `RESULTS_stage0.json` exists, any change to the rules, the estimators or the adoption
  rule gets a new recipe id and is reported as such (REVIEW_1 #8).
- **REVIEW_2 (execution review, after Stage B, before any score).**
  - **Truth check step set.** The check compares HW with the truth over **all labelled steps**, the same set HW is
    fitted on. The first-written version (scored steps of evaluated answers) leaves out PRMBench's error-free control
    answers. It is still reported beside the main check.
  - **Discriminator, declared now.** If psi_HW < psi_true, the HW failure points to a position effect in the telemetry
    vote. If psi_HW > psi_true, it points to dependence between the PRM and the telemetry. The Stage B signatures alone
    cannot tell these apart (REVIEW_2 #1).
  - **Reference rows and parity gates** now run for every cell, including those not estimable in Stage B. Those cells
    are reported as "not estimable under the frozen confidence cutoff".
  - **The refit bootstrap's unit-weight row** must reproduce the point contrast (a gate).
  - **The ProcessBench truth check is indicative only.** Its psi is the psi of the first error, not of all erroneous
    steps.
  - None of these changes alters an adoption outcome, because no cell passed Stage B.
