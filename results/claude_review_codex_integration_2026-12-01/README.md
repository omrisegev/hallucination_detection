# Review of the Codex integration line (Nov 26 - Dec 1, 2026), Claude, 2026-12-01

Scope: verify the conclusions of the Codex threads "בחן את מצב הפרויקט והצע צעדים" (Nov 28) and
"סקור שיחות ומסקנות ניסוי" (Nov 30 - Dec 1). Dev labels are used only to evaluate. No frozen file was
changed. Everything here is development evidence on data the project has already inspected; the two
head-swap rows below were chosen after seeing the results.

Run (main `.venv`, CPU, about 2 minutes): `python -B replay_recal.py <this dir>` first, then each other
script. Logs: `log_*.txt`.

## 1. Change point vs SynCal on the PB test side (`cp_test_ci.py`)

Source: `../ssl_pb_change_point_fallback_holdout_2026-11-30/FROZEN_FLAGS.npz`, gold
`../prm_boost_processbench_v1/local/processbench_gold.json`. N = 1,705 answers, 1,419 question groups.
An independent F1 implementation (`pbstats.py`) reproduces all four archived F1 values.

- Change point alone minus SynCal: +0.79 F1, 95% CI [-0.24, +1.83], 4,000 question-group draws.
- 151 answers changed: 39 exact hits rescued, 25 lost. 20 of the 39 rescues have the error at step 1.
- The archived RESULT.json reports this comparison without an interval.

## 2. Dec 1 recalibration, compared at the same opening rate (`replay_recal.py`, `matched_open.py`, `tradeoff_*.py`)

`replay_recal.py` re-runs `../ssl_position_recalibration_dev_v1_2026-12-01/run.py` in memory and asserts
equality with all sealed flags (3 arms x 2 panels x 2 benchmarks: PASS). It saves both heads' real-dev
scores per arm, which the sealed files do not contain.

- The matched control ("original_recalibrated") has the same real-dev scores as frozen SynCal. Only its
  threshold differs, because the synthetic prefixes rebuild `realized_z` inside each prefix
  (`rz_prefix_check.py`). PB full dev: tau 1.40 -> 1.80, opened answers 67.4% -> 59.3%.
- Opened answers after recalibration, PB full dev: 67.4% SynCal, 59.3% control, 78.1% step correction,
  69.3% step + token. The true error share is 64.6%.
- With each arm's threshold set so that 67.4% of answers open (no labels needed), PB full dev
  (1,695 answers):
  - step correction: 45.25 vs 43.64 F1, +1.62 [-0.21, +3.41]; exact 350 -> 359, clean 358 -> 375.
  - step + token: 45.15, +1.52 [-0.04, +3.13]; exact 350 -> 358, clean 358 -> 369.
- 343-answer evaluation panel: +1.66 [-2.68, +6.70] and -0.37 [-5.00, +3.83]. This panel is too small
  for effects of this size.
- Head swap at the same opening rate (`head_swap.py`), PB full dev:
  - corrected global score with the original within-answer score: +2.24 [+0.70, +3.83] (step correction),
    +1.98 [+0.69, +3.36] (step + token);
  - corrected within-answer score with the original global score: +0.01 [-1.01, +1.05] and +0.41 [-0.64, +1.53].
  - Answer-level AUC of the gate score (max global score over GAP candidates, error vs clean answer):
    0.795 -> 0.817 / 0.823.
- PRMBench full dev at SynCal's flag count (5,154 official steps, `head_swap_prmb.py`): every arm and swap
  lies within 68.71-69.33, vs 68.91. On the evaluation panel the curves of the control and the step + token
  arm overlap at matched flag rates (`log_tradeoff_prmb.txt`). The reported +0.99 [+0.22, +1.75] is the
  control's own threshold, which flags 10.9% of steps (69.40). The same scores at SynCal's threshold give 71.00.

## 3. How stable is SynCal's threshold? (`syncal_tau_bootstrap.py`, no labels)

The 2,111 PB synthetic pairs are resampled by parent answer (200 draws), tau is re-selected with the archived
`calibrate()`, and each tau is mapped to the share of real PB dev answers it opens.

| representation | all pairs | 90% range over resamples |
| --- | ---: | ---: |
| original (prefix `realized_z` rebuilt) | 0.593 | 0.588-0.670 |
| step correction | 0.781 | 0.696-0.788 |
| step + token | 0.693 | 0.668-0.771 |

The selection noise alone spans about 8-9 points of opening rate with all pairs; the 439-pair calibration
subset is noisier. The step-correction range does not overlap the original one, so that arm's synthetic optimum
is also shifted. Its F1 curve drops steeply above about 72% opened (45.0 at 72%, 41.7 at 78%, `log_tradeoff_pb.txt`).

## Reading

- The fixed-gate run of Nov 30 changed only the within-answer score, which is the half that does not help on PB.
- On PB, the position correction improves the global score: at a fixed opening rate it opens erroneous
  answers more selectively and finds more first errors. Synthetic recalibration then moved the operating point
  and hid this.
- The PRMBench gain over the matched control comes from the threshold, not the representation.
- SynCal's threshold is not stable across representations or prefix construction. This is the weakest
  component exposed by the integration.
