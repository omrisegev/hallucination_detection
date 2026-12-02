# Clean-host calibration of SynCal's step threshold: oracle value and label-free feasibility (dev only)

Written 2026-12-02, before any labelled number of the arms below was computed. Dev side only; no test metric, no test
label. Development evidence on already-inspected data (every dev label was used before by Steps 530-534).

## Question
Bracha: the synthetic errors are planted into real host answers that may already contain real errors, so the
pseudo-clean side of the calibration is contaminated. Omri asks first: (a) was calibration on truly clean hosts ever
tried; (b) is there value in it at all. This study measures (b) with an oracle (label-using) host filter, as an upper
bound, before anyone builds a label-free two-stage method.

## Fixed inputs (read only)
- Pairs: the 2,111 PB / 6,907 PRMB matched-prefix pairs of rule C
  (`results/ssl_step_threshold_v1/dev_rule_agentS2/out/RULES_<bench>.npz`; pair i = pseudo-clean answer i, pseudo-wrong
  answer n+i, k = pseudo_kerr[n+i]); pseudo subsets from `results/ssl_drop_energy_js_dev_v1_2026-11-26/<bench>_SYNTHETIC.npz`.
- Pseudo GAP flags: RULES `pseudo_flags` (both scores, as in the Dec 2 recalibration).
- Original score: pseudo RULES `pseudo_sg`; real dev `score_original` of
  `results/ssl_corrected_global_score_v1_2026-12-01/FROZEN_<bench>_dev.npz`.
- Corrected global score: pseudo `step_position_pseudo_global` of
  `results/ssl_position_recalibration_dev_v1_2026-12-01/<bench>_PREDICTIONS.npz`; real dev `score_corrected` (FROZEN).
- Real dev GAP flags: FROZEN `gap`. Dev labels: `results/ssl_feature_diagnostics_v1_2026-11-26/replay/<bench>_dev.npz`
  (`lab`, `err`, `keep`, `sub`, `group`; the Stage 1 label source of the corrected-score study; dev only).

## Calibration procedures (unchanged)
- Original (rule C): one `calibrate` on the selected pairs: tau = (1 - beta) quantile of the score over GAP-flagged
  pseudo-clean steps; beta on the .01 grid maximizes the pseudo-metric (PB: mean over 4 subsets of HM(exact hit at k,
  no flag on pseudo-clean); PRMB: PRMScore, error step = k, all pseudo steps kept); ties -> largest beta.
- Corrected (Dec 2 `recalibrated_tau`): median of `calibrate` over 200 bootstrap draws of the selected pairs' unique
  parents (fresh `default_rng(20261118)` per call).
- A vectorized implementation is used for speed; it must reproduce the archived functions exactly (gate below).

## Gates (stop if any fails)
1. tau_all reproduces 1.4023637527655426 / 2.035306788637433 (original) and FREEZE.json recalibration tau
   1.1048307857604516 / 1.8091975308112014 (corrected), with both the archived functions and the vectorized ones.
2. Real flags gap & (score > tau_all) equal the frozen `syncal_frozen` / `corrected_global_recalibrated` arrays; dev
   metrics reproduce 43.6362 / 68.9099 (SynCal) and 1,266 opened PB answers (corrected recalibrated).
3. Contamination of pseudo-clean prefixes reproduces 48.32% PB / 48.82% PRMB (EVAL.json); variant B 32.53% / 15.55%.
4. The beta-grid real ceiling of the original reproduces 44.0931 (beta .46) / 69.1908 (beta .51) (EVAL.json).
5. Vectorized pseudo and real metrics equal the archived `pb_metrics` / `prmscore` / `RA.score_flags` and the
   independent `pb_f1_indep` / `prmscore_indep` (red-team copies) on checked cases.

## Arms (per benchmark x score)
1. `all`: all pairs.
2. `clean_prefix` (oracle): parent steps 0..k error-free. PB: parent lab == -1 or lab > k. PRMB: no `err` in 0..k.
3. `clean_answer` (oracle): parent answer error-free (PB lab == -1; PRMB no `err` step).
4. `random`: 50 uniform draws without replacement of |clean_prefix| pairs (seed 20261202 + d). Median, 5-95% and range.
5. `random_matched` (secondary): 50 draws with the clean_prefix counts in each stratum (family, PB subset, min(k, 12));
   separates "cleaner" from "different length / subset / family mix".
6. `ceiling`: best tau on real dev labels, exact (all distinct GAP-flagged score values) and on the beta grid of the
   all-pairs reference. Label-calibrated reference, not a method.

Evaluation on real dev: flags = gap & (score > tau); first flag = prediction. PB official F1, opened share, exact
first-error hits, clean answers with no flag; PRMB PRMScore on kept steps, opened share, flag counts. Paired 95% CI vs
the `all` arm of the same score and mode: question-group bootstrap `Boot(group, 2000, 20261118)`, `RA.diff_ci`.

Two modes:
- in-sample: tau from all selected dev pairs, applied to all dev answers;
- cross-fitted: 2 folds of question groups (groups sorted by sha256('20261202|bench|group') within strata of joined PB
  subsets, alternately assigned). tau from the selected pairs whose parent is in one fold, applied to the other fold's
  answers; swap; score all dev answers. The ceiling's cross-fitted version picks the exact best tau on one fold's
  labels (midpoint of the maximizing interval) and applies it to the other fold. Random draws use per-fold sizes.

Value criterion (fixed now): clean-host calibration has value only if the clean arm beats `all` (paired CI) AND beats
the random same-size control (its metric above the random 95th percentile and a paired CI vs the arm at the median
random tau). Omri's reading (a mostly positive CI with lower bound slightly below 0 counts as positive) is reported
next to the strict one. Interpretation is against the ceiling's room.

## Label-free host selections (diagnostic, not candidates)
Stage 1 = each score's own `all` calibration applied to the real dev answers (the parents). Rules, fixed now:
- (i) parent's first stage-1 flag after k, or no stage-1 flag;
- (ii) parent's first GAP flag after k (variant B; identical for both scores);
- (iii) parent has 0 stage-1 flags;
- (iv) parent's maximum score over all its steps is in the lowest third of that maximum over the real dev answers.
Report pairs and truly clean (clean_prefix) share vs 51.68% PB / 51.18% PRMB over all pairs. For rule (i) only: stage-2
tau with the score's own procedure and the dev metric, in-sample and cross-fitted (nested: stage 1 also from the
calibration fold). Labelled "first feasibility look". No rule is tuned or added after results.

## Over-opening diagnostic (label-using, post-evaluation)
For each score at its `all` and `clean_prefix` tau: opened share of real clean / erroneous answers; pseudo opened share
of pseudo-clean (all and truly clean) and pseudo-wrong prefixes. For pairs whose parent is fully clean: share opened
(A) on the re-processed prefix, (B) on the real full-answer scores restricted to steps 0..k, (C) on the real full
answer. A vs B isolates prefix re-processing; B vs C isolates the steps after k.
