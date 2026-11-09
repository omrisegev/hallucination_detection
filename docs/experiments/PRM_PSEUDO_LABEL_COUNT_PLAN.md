# PRM votes as pseudo-labels for the per-answer count: plan (2026-11-09)

> **Outcome (Step 528, same day): negative.** The experiment was run under `results/prm_pseudo_label_count_v1/PROTOCOL.md`; the equations with their learned terms are in that protocol's section 2. The independence assumption fails in every cell. See `NEGATIVE_RESULT.md` and `REPORT.html` there.

Omri's idea: use the PRM's own votes as pseudo-labels, self-supervised and fitted on the whole cell or part of it, to
calibrate the step probability so that each answer gets the right number of flags. This is a plan only. No experiment
has been run for it.

It was prepared with three parallel agents:
- theory and identifiability;
- an audit of earlier experiments, Markov attempts included;
- concrete algorithms and an evaluation protocol.

Their numbers were spot-checked against the cited files. Every number here is development evidence on data that has
already been inspected.

## 1. The mathematical basis

Notation:
- Y: the true step error.
- V = 1[p > .5]: the PRM vote, where p is the PRM's error probability.
- psi = P(V=1 | Y=1): the PRM's sensitivity.
- eta = P(V=0 | Y=0): the PRM's specificity.
- s: a score built from telemetry only, with the PRM excluded.

Assume the telemetry and the PRM are conditionally independent given Y, with noise that depends only on the class:
`P(V=1 | s) = (1 - eta) + (psi + eta - 1) * P(Y=1 | s)`.

Two consequences:
- **Which steps.** P(V=1 | s) is an increasing affine function of P(Y=1 | s). A student trained on PRM votes therefore
  ranks steps the same way as a student trained on true labels (Menon et al. 2015; Natarajan et al. 2013). No noise
  rates are needed.
- **How many.** The count needs psi and eta. Over the whole cell, the error rate is
  `b = (r_V - (1 - eta)) / (psi + eta - 1)`, where r_V is the PRM flag rate (the Rogan-Gladen correction for an
  imperfect test). The telemetry only moves this total between answers.

So the pseudo-label idea splits into two separate problems:
- **(i) The cell budget:** estimate psi and eta without labels, preferably from second moments only. Third moments
  (Jaffe's tensor) are what made the prevalence follow the vote thresholds in Steps 503, 504 and 523.
- **(ii) The allocation:** decide which answers receive the budget.

Rules for every variant:
- The student uses telemetry only.
- Everything learned is cross-fitted on 5 folds grouped by source question.
- The PRM enters the final posterior once, as the likelihood of one binary vote. Telemetry then cannot override a weak
  PRM as it did in Steps 526/527 (log-odds spread up to 13.8 logit on RLHFlow).
- Count models use global (un-normalized) telemetry. Per-answer z removes the answer level, so it cannot carry an
  answer-level count (Step 503). The ranking stays on C4.U.

## 2. What the earlier evidence says (decisive for where to expect a gain)

| finding | number | file |
|---|---|---|
| On PRMBench the total budget is already about right | C4.U 2.23 / 2.21 / 2.03 / 1.87 flags per answer vs true 1.89 | results/gsp_gap0_v1/TABLES.md |
| On PRMBench the gap is allocation, not budget | true allocation with our budget 76.04 vs GAP 70.97; fixing the budget alone closes ~0% | results/count_decomposition_v1/SUMMARY.md |
| The PRM's answer-level signal barely predicts the true count on PRMBench | Spearman .21 (sum) / .11 (rate) | results/rate_allocation_v1/SUMMARY.md |
| PRMBench has a construction prior of ~2 errors per answer | top-2 in every answer = 0.6808, with no score | results/answer_gate_v1/SUMMARY.md |
| Self-training calibration of C10's posterior with the raw PRM, budget fixed (close to this idea) | PRMBench -1.73 / -1.72 / -1.25 / -3.24 | results/rigorous_recipe_v1/threshold_study/C_selfsup_continuous/cont.log |
| Platt calibration with TRUE labels still does not give a better count | loses to GAP in 20/20 repetitions | results/count_calibration_v1/SUMMARY.md |
| Where the budget is wrong | Hard2Verify C4.U prevalence .18 vs true .40; ProcessBench GAP votes can never say "no error" | Step 518, Step 521 |
| Markov / HMM | over-counts 2-3x (Step 485); leaves the count unchanged (Steps 494, 509); forward extension helps Socratic and hurts PRMBench in every cell (Step 510) | results/rigorous_recipe_v1/markov_stage3 |

**Reading:**
- Part (i), the noise-corrected budget, is genuinely new. It targets the cells where the budget is wrong: Hard2Verify,
  and the "no error" decision on ProcessBench.
- Part (ii), allocation, is where PRMBench is lost. There the earlier evidence is negative: the PRM's answer-level
  signal is weak, and close self-training variants already failed. A PRMBench gain needs answer-level information from
  the global telemetry that the PRM does not have.
- The old Markov models were stationary chains. The only Markov variant not yet tested is an absorbing first-error
  chain ("from the first error on"). It fits ProcessBench, not PRMBench, whose errors are not a suffix.

## 3. The candidate (one new recipe id; C4.U itself unchanged)

`C4U-rank + PRM-noise-corrected count`:
1. **Ranking:** C4.U's frozen rank.
2. **PRM noise rates (psi, eta) without labels, by three estimators, all reported:**
   - **(a) Hui-Walter:** latent-class model over S = 3 strata that differ in prevalence. Second moments only; a
     2-df goodness-of-fit test.
   - **(b) Confident subset:** train the student on steps with p < .05 or p > .95. Fix the class densities of s there,
     then fit the full-cell error rate by EM over the mixture weight (Saerens 2002). This is Omri's "part of the cell
     suffices" idea.
   - **(c) Anchor bounds:** the tails of the isotonic map from s to P(V=1). This gives an interval for b, not a point
     estimate.
3. **Allocation** (two arms):
   - **A:** a cross-fitted Poisson regression from answer-level global telemetry to the noise-corrected PRM count of
     each answer, combined with that count by precision weighting.
   - **C:** an isotonic map from the C4.U rank to P(V=1), with an answer-level shift from global telemetry, then the
     noise correction.
4. **Readout:**
   - **Count:** k = round(sum of the noise-corrected posterior q) per answer; k = 0 is allowed.
   - **Flags:** the top k by C4.U rank.
   - **ProcessBench:** the first flag, or "no error" when k = 0.
5. **Optional, ProcessBench only:** an absorbing first-error chain with the PRM vote as a noisy observation, and a
   learned "no error" mass.

## 4. Pre-declared protocol (committed before any score is read)

**Stage 0, label-free diagnostics only, no score read. Stop if any fails.**
- psi and eta must agree across estimators (a) / (b) / (c).
- They must not move with the telemetry threshold or the confidence cutoff (.02 / .05 / .10).
- The Hui-Walter goodness-of-fit test must not reject.
- psi + eta - 1 must be at least .2.
- The point estimate of b must fall inside the anchor interval.

**Stage 1, scores.**
- **Cells:** 4 PRMs on PRMBench (primary), then ProcessBench and Hard2Verify. One PRM per cell, never pooled.
- **References:** PRM native; frozen C4.U (reproduced against c4u_external_v1/FIXED.json); the Step 527 mixture.
- **Controls:**
  - constant k for every answer;
  - the same model with targets shuffled across answers (does the gain come from the PRM pseudo-labels?);
  - the oracle true count with C4.U's rank, as a labelled ceiling.
- **Metrics:**
  - official PRMScore and its categories; within-AUC;
  - count MAE against the true count;
  - share of answers with no flag against 13.4%. Use one definition: scored (keep) steps on evaluated answers. Step
    527's table counted all steps, which is why C4.U showed 0.3% there and 11.1% in gsp_gap0_v1;
  - ProcessBench F1, and the share of "no error" against 34.7%.
- **Uncertainty:** paired bootstrap on the same question-grouped draws. Folds are part of the method; the out-of-fold
  predictions are frozen.
- **Adoption rule on PRMBench:**
  - beat frozen C4.U with a CI lower bound > 0 in at least 3 of 4 PRMs;
  - no PRM significantly below C4.U;
  - beat constant k and the shuffled-target control in at least 3 of 4.
  - Otherwise write NEGATIVE_RESULT.md.
  - If the budget arm helps Hard2Verify or ProcessBench but not PRMBench, report that as a benchmark-specific result,
    not as a general improvement.

**Stage 2, does limited data suffice.** Refit the maps on 10 / 25 / 50 / 100% of the training-fold answers (5 seeds,
sampled by source question) and always score the full held-out population. The claim holds if 25% falls inside the
100% bootstrap interval in at least 3 of 4 PRMs.

**Run order:**
1. Parity gates.
2. Stage 0 on PRMBench Qwen-7B as a feasibility check (no score read).
3. Commit and tag the protocol.
4. All cells.
5. Stage 2.
