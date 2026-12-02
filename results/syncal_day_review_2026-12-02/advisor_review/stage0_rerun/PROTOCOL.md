# Corrected global score at SynCal's operating point: pre-declared protocol

Written 2026-12-01 by Claude, before any new arm below was run on a test side. **Status: draft until Omri approves.**
On approval, this file is committed and tagged `corrected-global-stage0` before anything runs. Its sha256 is recorded
in every FREEZE.json of this directory.

## Question

1. **Primary.** SynCal keeps a GAP flag only where the global risk score passes its threshold. Replace that global
   score with its position-corrected version and keep everything else, including how many answers (ProcessBench)
   or steps (PRMBench) get flagged. Does ProcessBench F1 rise without a PRMBench loss?
2. **Secondary.** Does the change-point location rule add on top of the corrected global score? This is the
   combination of the three recent directions, never tested before.

## Why: evidence so far (all development, already-inspected data)

- PB dev, 1,695 answers, at SynCal's own share of flagged answers (1,143), original GAP with the corrected global
  score: F1 45.87 vs 43.64, +2.24 [+0.70, +3.83]. Exact first errors 350 -> 371; clean answers cleared 358 -> 375.
  The corrected within-answer score alone gives +0.01. Source:
  `results/claude_review_codex_integration_2026-12-01/` (README.md, `log_head_swap.txt`). This configuration was
  identified after seeing the dev results.
- Answer-level AUC of the global score (maximum over GAP candidates, erroneous vs clean answer): 0.795 -> 0.817.
- PRMBench dev at SynCal's number of flagged official steps: 68.71 vs 68.91 (`log_head_swap_prmb.txt`).
- Change point on SynCal's own scores, PB test: +0.79 F1 [-0.24, +1.83] (`log_cp_test_ci.txt`). Unconfirmed.
- Synthetic recalibration of SynCal's threshold is unstable across representations. Its share of flagged PB
  answers ranged 59-78% (true 64.6%), with an 8-9 point spread under resampling of the synthetic pairs
  (`log_syncal_tau_bootstrap.txt`). The primary arm therefore transfers SynCal's operating point instead of
  re-selecting a threshold.

## What is fixed (all from existing artifacts)

1. **Original representation, within-answer score and GAP candidates:** exactly SynCal's. Dev: the replay arrays
   `results/ssl_feature_diagnostics_v1_2026-11-26/replay/<bench>_dev.npz`. Test: `results/ssl_step_threshold_v1/out/`
   `PHASE1_TEST_FLAGS.npz` (PB) and `PRMB_PHASE1_TEST_FLAGS.npz` (PRMBench).
2. **SynCal thresholds:** PB tau = 1.4023637527655426; PRMBench tau = 2.035306788637433.
3. **Step-position correction:** per-position medians of `chosen_surprisal` (column 2), `realized_z` (11) and
   `realized_drv` (12), positions capped at 9. Fitted on each benchmark's unlabeled dev pool with `pos_table` and
   applied with `pos_center_table` from `results/realized_z_stability_v1/agent_feature_fix/transforms.py` at
   commit a424b15d (`code.zip` sha256 75b1a7af0eda2b7e7682c30987f392ec6acddecf8743ae0d321536fce8812e2f). These are
   the tables `tables['step_position']['step_position']` of `results/ssl_position_recalibration_dev_v1_2026-12-01`.
4. **Corrected global score:** RankGauss reference and L-SML weights fitted on the corrected dev matrix with
   `fit_maps(x1, x2, 'lsml')` (`results/ssl_synthetic_readout_dev_v1_2026-11-27/phase1.py`). The orientation comes
   from the same fit. Test sides use these dev-fitted maps and dev-fitted tables, as SynCal's test phase does. On
   dev this score equals `step_position_s2` of the review replay.
5. **Operating-point transfer (no labels):** on each evaluated pool, count what frozen SynCal flags:
   - PB: k = answers with at least one surviving flag;
   - PRMBench: k = surviving flagged steps over all steps (the official evaluation mask is not used).

   The new threshold is the midpoint between the k-th and (k+1)-th largest of these values:
   - PB: each answer's maximum corrected global score over its GAP candidates;
   - PRMBench: the corrected global scores of GAP candidate steps.

   Ties at the boundary are reported, and the midpoint is kept.

   Expected k from the frozen SynCal flags: PB dev 1,143 answers, PB test 1,183 answers, PRMBench dev 5,444 steps.
   PRMBench test is counted in Stage 0.
6. **Change point** (`results/pb_f1_search_v1/agents/agentP1/FROZEN.md`, variant V1). Compute
   t* = argmax over t = 1..m-1 of sqrt(t(m-t)/m) * (mean x[t:] - mean x[:t]) on the arm's own global score, taking the
   first maximum. C0 is the earliest kept flag. Report t* if t* < C0 and x[t*] passes the arm's threshold. The flag set
   is the kept flags plus t*. Closed answers stay closed.
7. **Metrics and uncertainty:** PB official F1 (mean over the four subsets of per-subset harmonic means); PRMBench
   official PRMScore; paired question-group bootstrap, 2,000 draws, seed 20261118.

## Data

- ProcessBench: dev 1,695 answers; test 1,705 answers in 1,419 question groups.
- PRMBench: dev 3,499 answers; test 3,470 answers in 353 groups.
- Split: `SPLIT.json` as hashed by the earlier runs.
- **Both test sides were used before:** SynCal on 2026-11-19, the change point on 2026-11-30, and the GAP-only
  position correction on the other computer. A test result here is a declared second look. It is retrospective
  evidence, not untouched confirmation.

## Arms

| name | GAP candidates | global score | threshold | reported location |
| --- | --- | --- | --- | --- |
| `syncal_frozen` (reference) | original | original | frozen tau | earliest kept flag |
| `corrected_global` (**primary**) | original | step-position corrected | transferred operating point | earliest kept flag |
| `corrected_global_change_point` | original | corrected | transferred | change point on the corrected score |
| `syncal_change_point` | original | original | frozen tau | change point on the original score |
| `corrected_global_mean` (control) | original | arithmetic mean of the same corrected RankGauss columns (`fit_maps(..., 'mean')`) | transferred | earliest kept flag |

Dev only, descriptive (Stage 1):

- `token_corrected_global`: the step-and-token global score of the Dec 1 run, at the transferred operating point;
- `corrected_global_recalibrated`: SynCal re-selected on corrected synthetic prefixes, taking the median of 200
  thresholds over resamples of parent answers. This tests a standalone calibration.

## Endpoints

- **Primary (PB test):** F1(`corrected_global`) - F1(`syncal_frozen`), with its paired 95% CI.
- **Success:** both of the following hold.
  - The PB lower bound is above 0.
  - PRMBench test is non-inferior: the lower 95% bound of PRMScore(`corrected_global`) -
    PRMScore(`syncal_frozen`) is above -0.50. The margin is the size of SynCal's own PRMBench gain over no gate
    (+0.39).
- **Secondary (reported, no claim):**
  - `corrected_global_change_point` vs `corrected_global` (does the change point add?);
  - `corrected_global_change_point` vs `syncal_change_point` (does the corrected score add?);
  - `corrected_global` vs `corrected_global_mean` (does L-SML add over averaging?);
  - per-subset F1, exact first errors, clean answers cleared, rescues and losses by gold step, answer-level AUC
    of the global score;
  - PRMBench TPR / FPR on erroneous steps and flag rate.

## Procedure

**Stage 0 (no labels).**

1. Copy `/private/tmp/rz-planning.MljJwP` (code.zip, `tokens/`, `tok_v3v4/`, `frozen/token_level/TABLES.json`) to
   `local_cache/rz_bundle_a424b15d/` and verify every sha256 against `FREEZE.json` of the Dec 1 run.
2. Pass these parity checks:
   - the frozen SynCal dev flags on both benchmarks;
   - dev-fitted maps applied to the test-side raw features reproduce `s0T`, `sgT`, the GAP flags and `flagsC` of
     both PHASE1 test files;
   - the dev corrected global score equals the review replay;
   - `syncal_change_point` reproduces the PB test predictions of `results/ssl_pb_change_point_fallback_holdout_2026-11-30`.
3. Write the predictions of every arm to `FROZEN_<bench>_<side>.npz`.
4. Write `FREEZE.json` with the hashes of inputs, code and this file.

No gold file is opened.

**Stage 1 (dev labels, development evidence).**

- Evaluate every arm on dev.
- Required reproduction: `corrected_global` on PB dev opens 1,143 answers, F1 45.87, exact 371, clean 375. Any
  mismatch stops the run until it is explained.
- Dev results of other arms change nothing below.
- Commit and tag `corrected-global-stage1`, report, and wait for Omri's go-ahead.

**Stage 2 (test labels, once).**

- Evaluate the frozen test predictions and report every arm.
- No arm, threshold or endpoint changes after this point.
- Commit and tag `corrected-global-stage2`.

**Stage 3 (before any number reaches an advisor document).**

- `/red-team`: independent recomputation, population coverage and a shuffled-label null.
- If the primary fails, write `NEGATIVE_RESULT.md`.
- Add the HISTORY.md and PROGRESS.md entries.

## Interpretation (fixed now)

- **Primary passes:** the corrected global score becomes a new candidate recipe (`SynCal-corrected-global-v1`) with
  retrospective test support. The next step is untouched confirmation.
- **PB point estimate above 0, interval includes 0:** promising, unconfirmed.
- **PB at or below 0, or the PRMBench margin fails:** the dev finding did not transfer. Write a negative result.
- **Change point:** descriptive here. Including it in the recipe is decided only on untouched data.

## Limits

- The motivating dev configuration was chosen after seeing dev results, so the dev estimate is probably inflated.
- The operating point comes from SynCal on the original representation, so the corrected score is not yet a
  standalone recipe. The standalone calibration is the dev-only arm here.
- CPU only, existing telemetry, no new inference, no GPU and no Drive write.

## Decisions for Omri before running

1. Step-only correction as the primary (simpler, no token tables; dev +2.24) rather than step and token (dev +1.98).
2. The PRMBench non-inferiority margin of -0.50.
3. Untouched confirmation data for the step after Stage 2: still to be chosen.
