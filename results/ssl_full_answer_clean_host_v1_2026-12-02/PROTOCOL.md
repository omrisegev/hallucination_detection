# Full-answer clean-host calibration of SynCal's step threshold: oracle value (dev only)

Written 2026-12-02, before any labelled number of the new arms below was computed. Dev side only. No test file, test
label or test metric is opened. This is development evidence on already-inspected data: every dev label was used
before, by Steps 530-535.

## Question

Step 535 found two things:
- calibrating SynCal's tau on oracle-clean *prefix* hosts lowers PB F1;
- the prefix design's bigger problem is that prefixes stop at step k.

Bracha's idea can also be tested in a design that covers the later steps: full-answer pairs with clean hosts. Does
knowing which hosts are fully clean help the full-answer calibration?

The oracle (labels choose the hosts) is measured first, against random same-size controls. A label-free two-stage
version is looked at only if the oracle shows value.

## Fixed inputs (read only)

- **Real dev answers.** `Phase.features` (FEATURE_KEYS only) and
  `results/ssl_corrected_global_score_v1_2026-12-01/FROZEN_<bench>_dev.npz` (`gap`, `score_original`,
  `score_corrected`, `syncal_frozen`, `corrected_global_recalibrated`).
- **Child telemetry.** The V3/V4 dev child exports in `results/ssl_drop_energy_js_dev_v1_2026-11-26/inputs/`, through
  `D.load_pool`, `RA.aligned` and `RA.parent_index`. These are the same pools the prefix pairs were cut from.
- **Pair identity.** `<bench>_SYNTHETIC.npz` (parent, family, k, order).
- **Prefix incumbent.** RULES / Dec 1 PREDICTIONS, as in `results/ssl_clean_host_calibration_v1_2026-12-02/`.
- **Corrected-score maps.** The a424b15d bundle's transforms and `TABLES.json`, refit exactly as the red team did. Parity
  to `score_corrected` must hold to 1e-9.
- **Dev labels.** `lab`, `err` and `keep` from `results/ssl_feature_diagnostics_v1_2026-11-26/replay/<bench>_dev.npz`.
  They are used only by gates 5 and 7, which reproduce existing arms, and by Stage B.

## Pairs

The pairs are the same 2,111 PB / 6,907 PRMB pairs as rule C's, with the same parent, child and k, in the same order.

- **Pseudo-clean:** the parent's real full answer. Its rows, GAP flags and scores are the real dev ones, not
  re-processed. Gate 3 checks that recomputing them with the same functions gives the frozen arrays.
- **Pseudo-wrong:** the child's full answer, with all n steps; the pseudo first error is k. The child always has the
  parent's step count.
  - The steps after k are re-scored with the corrupted step k in context. Their telemetry differs from the parent's in
    every pair that has steps after k (`logs/INSPECT_CHILDREN.json`).
  - Before k, the telemetry equals the parent's in every V3 child. The exceptions are 1 of 3,489 PRMB V3 children,
    13 of 421 PB V4 children and 342 of 3,418 PRMB V4 children. In those, the difference spans all channels, at up to
    15 steps before k (`logs/PROBE.json`).
  - The prefix design shares this property; it is not corrected here.

**Normalizations: every per-answer one runs over the full answer.**
- **realized_z (column 11)** is the per-answer despiked z, computed at extraction over the full answer. For the parent
  that answer is the real one; for the child it is the child's own full answer.
  - It is not restandardized.
  - The prefix design needed a restandardization because prefix rows carried the full answer's normalization.
  - Over full answers, the restandardization that `A.prefixes` applies is an identity up to float rounding: the probe
    shows per-answer |mean| < 3.5e-8 and sd 1 or 0, with no empty steps in any dev pool.
- **Head 1:** the per-answer z of each channel. The digit channels use only their digit-active steps.
- **GAP:** the per-answer z of s1, then the largest-gap count, capped at ceil(n/2).
- **Original score:** RankGauss fitted on the dev raw matrix (global and fixed) @ frozen weights2.
- **Corrected score:**
  - Columns 2, 11 and 12 become the answer-z over the full answer minus the frozen dev position-median table, with
    bucket min(pos, 9).
  - Then RankGauss of the corrected dev matrix @ the frozen corrected head-2 weights.
- **Nothing is refitted:** not weights1, weights2, the tables or the maps. Head 2 is not refitted, so the head-2
  partition near-tie (Step 535) plays no role here.

**Historical path.** Step 530 built the same pairs through agentS2's `prefix_pool` with e = n - 1, the same path as
`A.prefixes` on full answers. It is used only for gate 5.

## Calibration

**Rule C on the selected pairs.**
- tau is the (1 - beta) quantile of the score over the GAP-flagged pseudo-clean steps, that is, over the selected
  hosts' real GAP-flagged steps with pair multiplicity.
- beta runs over the grid 0 to 1 in steps of .01. The pseudo-metric picks its maximum, and ties go to the largest beta.

**The pseudo-metric, adapted to full answers.**
- **PB (unchanged formula):** the mean over the 4 subsets of HM(exact hit, clean host unflagged).
  - An exact hit means the first kept flag of the child's full answer is at k.
  - A clean host is unflagged when its full answer has no kept flag.
  - The child's steps after k cannot change a first-flag hit, except through head 1's per-answer GAP rule.
- **PRMB primary (convention a, as in rule C and Step 530):** PRMScore over all pseudo steps, which are all kept.
  The error is the child's step k. Every other pseudo step is valid, including the child's steps after k.
- **PRMB secondary (convention b):** the child's steps after k are not scored. This is a sensitivity reported beside
  convention a; it is not part of the value criterion.

**Procedures.** Each score keeps its incumbent procedure, as in the prefix study:
- original score: a single calibration;
- corrected score: the median of 200 parent-bootstrap calibrations, with a fresh `default_rng(20261118)` per call.

The other procedure is reported as secondary, in-sample only.

A vectorized implementation (`FullCal`) must reproduce the reference functions exactly (gate 6).

## Arms (per benchmark x score)

1. `full_all`: all full-answer pairs.
2. `full_clean` (oracle): the parent answer is fully error-free (PB: `lab == -1`; PRMB: no `err` step).
3. `random`: 50 uniform draws, without replacement, of |full_clean| pairs. Seeds: `20261202 + d` in-sample and
   `20261202 + 1000 + d` cross-fitted, with per-fold sizes drawn within the fold. Reported as the median, the 5-95%
   range and the full range.
4. `random_matched` (secondary): 50 draws with full_clean's count in each stratum. The strata are family x PB subset x
   answer-length quintile of the pairs (`np.quantile(n_steps, [.2, .4, .6, .8])`, `searchsorted 'left'`). The draws
   reuse the `random` arm's seeds. This arm separates "cleaner" from "a different mix of length, subset and family".
5. `prefix_incumbent`:
   - in-sample: SynCal's tau (1.40236 / 2.03531) for the original score, and the corrected score's recalibrated tau
     (1.10483 / 1.80920);
   - cross-fitted: the same procedure on the prefix pairs whose parent is in the calibration fold.
6. `ceiling`: the label-optimal tau on real dev labels, exact; cross-fitted, the best tau on one fold's labels applied
   to the other fold. This is a label-calibrated reference, not a method.
7. Secondary arms:
   - `full_all` and `full_clean` under PRMB convention b;
   - the other procedure, in-sample.

## Evaluation on real dev

Flags = GAP & (score > tau). The first flag is the prediction.
- **PB:** official F1, opened share, exact first-error hits, clean answers with no flag, and opened clean / erroneous
  answers.
- **PRMB:** PRMScore on kept steps, opened share, flagged steps, and flagged error / valid kept steps.

**Two modes:**
- **cross-fitted (primary).** The 2 folds of question groups are the prefix study's (`X.folds`, seed 20261202). tau
  comes from the selected pairs whose parent is in fold f and is applied to the answers of the other fold. Then the
  folds swap, and all dev answers are scored.
- **in-sample (secondary).** tau comes from all selected pairs and is applied to all dev answers.

**Why the cross-fit is primary.** In the full design, the oracle's pseudo-clean side *is* the set of clean dev answers
that the clean-accuracy term then scores. Its in-sample tau is therefore close to a label-tuned threshold.
`full_all`'s in-sample use of the unlabeled dev answers as hosts is label-free, so it is a valid transductive method.

**Paired CIs.** These use a question-group bootstrap, `Boot(group, 2000, 20261118)`, with `RA.diff_ci`. The one-sided
share is the share of bootstrap deltas that are <= 0.

## Value criterion (fixed now; the same as the prefix study)

Full-answer clean-host calibration has value only if, in the cross-fitted mode, `full_clean`:
- (a) beats `full_all` (paired);
- (b) has a metric above the 95th percentile of the 50 `random` draws;
- (c) beats the arm at the median `random` tau (paired).

There are two verdicts. (b) is required by both:
- **strict:** the two-sided 95% CI lower bound is > 0 for (a) and for (c);
- **one-sided:** the bootstrap share <= 0 is below 5% for (a) and for (c).

Omri decides which verdict applies. Each benchmark x score is read on its own, with no pooling. `random_matched` and
the in-sample mode are reported beside the criterion. Interpretation is against the room up to the ceiling.

## Questions answered (descriptive, label-using, Stage B)

1. **Is the full-answer tau closer to the label optimum than the prefix tau?**
   - In-sample: tau - tau* and the regret (ceiling - metric), for `prefix_incumbent`, `full_all` and `full_clean`.
     Here tau* is the midpoint of the exact maximizing plateau.
   - Cross-fitted: the regret against the cross-fitted ceiling.
   - Paired CIs of `full_all` and `full_clean` against `prefix_incumbent`, reported as secondary contrasts.
2. **Does the full design fix the corrected score's over-opening?**
   - For the corrected score at `full_all` and `full_clean`: the opened share of real dev answers, and of real clean and
     erroneous answers.
   - Compared with 74.7% (prefix recalibrated), SynCal's 67.4% and the ceiling.
3. **How contaminated are the full-answer hosts?**
   - The share of pairs whose parent has a real error, overall, by family and by length quintile (Step 530: 64.57% PB,
     86.56% PRMB; gate 7).
   - The share of pseudo-wrong children whose real first error comes before k, i.e. whose pseudo label is wrong.

## Stage B2 (only if the oracle passes)

B2 runs only for a benchmark x score where the oracle passes the value criterion under either verdict. It applies one
label-free host rule, fixed now:
- **The rule:** the parent has no stage-1 flag.
- **Stage 1:** the same score's `full_all` calibration, applied to the real dev answers. In the cross-fit, stage 1 is
  nested within the calibration fold.
- **Report:** the number of pairs, the truly clean share, the stage-2 tau and the dev metric, both in-sample and
  cross-fitted.

This is a first feasibility look, not a candidate.

Property known in advance: every GAP-flagged score of the selected hosts is <= tau1, so tau2 <= tau1 by construction.
The rule can only open more answers than `full_all`.

## Gates (stop if any fails)

1. **SynCal tau on prefix pairs.** The archived path (r0/GAP, RankGauss, `A.calibrate`) reproduces 1.4023637527655426
   / 2.035306788637433, and `X.PseudoCal.single` gives the same.
2. **Corrected recalibration tau.** `G.recalibrated_tau`, run with the sealed Dec 1 pseudo global score, reproduces the
   FREEZE.json values 1.1048307857604516 / 1.8091975308112014, and `X.PseudoCal.bootmed` gives the same.
3. **Real side (label-free).**
   - The table equals `TABLES.json`.
   - The GAP flags and the original and corrected scores, recomputed by the same functions, equal the frozen dev
     arrays (to 1e-9).
   - gap & (score > tau) equals `syncal_frozen` / `corrected_global_recalibrated`.
4. **Pairs.** The parents, families, k and order equal `SYNTHETIC.npz`, and every child's length equals its parent's.
5. **Step 530 full design.**
   - The historical path reproduces n_pairs, beta, tau (4 decimals), the pseudo maximum (3 decimals), and the real
     zero-flag and keep shares (label-free).
   - The real dev metric at its tau reproduces 43.108 / 65.831. This is an existing arm, so this number is labelled.
   - The primary path's tau is reported beside it, equal or explained.
6. **FullCal.** `FullCal` equals `calibrate_ref` on the full layout:
   - for all pairs, 5 random subsets and 5 parent-bootstrap multiplicities;
   - for both scores, and for PRMB conventions a and b;
   - tau and beta exactly, and the metric to 1e-9.
   `FullCal.bootmed` also equals `G.recalibrated_tau` on the full layout for the corrected score.
7. **Contamination.** The parent wrong share reproduces 64.57% / 86.56% (Step 530 EVAL.json). This is a labelled number
   that already exists.

## Label hygiene

Stage A computes labelled numbers only for existing arms (gates 5 and 7). Before Stage B is approved, nothing is
computed from labels for any new arm: no oracle selection, no oracle tau and no oracle metric. The label-free taus and
opened shares of `full_all` may be computed and reported in Stage A.

## Amendment 1 (2026-12-02)

**When it was written.** After Stage A: all gates had passed, and Stage A was committed as 7bfac86e, tag
`fullanswer-cleanhost-stageA`. When this amendment was written, no labelled number of a new arm had been computed.
Stage A computed labelled numbers only for existing arms (gates 5 and 7) and ran dry runs with synthetic labels. These
are the orchestrator's decisions on the Stage A design questions.

1. **PRMB pseudo-metric.** Convention a stays primary, and convention b stays the declared sensitivity.
   - Convention a continues rule C and Step 530.
   - It also mirrors PRMBench's own step labels: only the listed error steps are negative, so a flag on any other step
     is a false alarm.
   - It is not switched because of the expected direction of tau.
2. **Mode.** The cross-fit is the primary mode, as declared. Every contrast compares arms within one mode.
3. **New secondary control, `random_matched_k`.**
   - 50 draws with `full_clean`'s count in each stratum.
   - The strata are family x PB subset x quintile of k over the pairs: `np.quantile(k, [.2, .4, .6, .8])`, with
     duplicate edges merged (`np.unique`), then `searchsorted 'left'`.
   - The seeds are the `random` arm's: `20261202 + d` in-sample, and `20261202 + 1000 + d` cross-fitted, drawn within
     the fold.
   - It is reported like `random_matched`: the arm at the median tau, plus a paired contrast against `full_clean`.
   - Why: Step 535 found that steps 0-1 drive much of the F1 change, so the error position is a plausible confounder.
4. **Descriptive composition (label-using, Stage B).** In both modes, for `full_clean`, `full_all` and every control arm
   (`random`, `random_matched`, `random_matched_k`), report three numbers:
   - the share of selected pairs whose parent is truly clean;
   - the share of selected pairs with k <= 1;
   - the median k/n, where n is the number of answer steps.

   For the control arms, each number is the median over draws, with the 5-95% range. In the cross-fit, a draw's
   selection is the union of its two fold selections.
5. **Unchanged.** The procedures, every other arm and the value criterion.

**File integrity.**
- GATES.json is unchanged and still records the pre-amendment protocol sha256.
- AMENDMENT_1.json records the old and new protocol sha256, the old length and the sha256 of `study.py`. The amendment
  is appended, so the first `old_length` bytes of this file still hash to the old sha256.
- `study.py` checks this chain before it runs.
