# Two checks of SynCal-corrected-simple-v1 before it becomes the primary candidate (2026-12-03)

Omri asked for two checks before promoting the simple candidate (`../syncal_simple_frozen_v1_2026-12-03/`) to primary:
1. Why Step 534's synthetic-tau arm of the same corrected score gave only +0.13 on ProcessBench dev, and the simple rule
   gives +3.26.
2. Whether a placebo version of the three corrected columns (the trio) does as well under the simple rule.

`check.py` ran on the **dev half only** (already read many times). It reads no test label. Output: `CHECKS_DEV.json`,
log `check.log`. Paired question-group bootstrap, 2,000 draws, seed 20261118, as in the freeze. Each placebo reruns the
whole rule: L-SML and RankGauss refitted on dev, and tau recalibrated on the synthetic pairs with SynCal's beta rule.
The refit of the real table reproduces the frozen G and tau exactly (row "real table refit").

## Answer 1: the difference is mostly the threshold, not the readout

ProcessBench dev, 1,695 answers, the same frozen G in every row:

| readout | tau | F1 | opened | vs SynCal [95% CI] |
|---|---|---|---|---|
| GAP & G > tau (Step 534's recalibrated arm) | 1.1048 (Step 534: median of 200 resamples) | 43.77 | 1,266 (74.7%) | +0.13 [-1.55, +1.85] |
| first crossing over all steps | 1.1048 | 43.27 | 1,270 | -0.37 [-2.70, +1.92] |
| GAP & G > tau, recalibrated on the simple rule's pairs | 1.2201 | 44.84 | 1,230 | +1.21 [-0.43, +2.91] |
| GAP & G > tau | 1.5397 (the simple tau) | 45.89 | 1,145 | +2.26 [+0.63, +3.90] |
| **first crossing over all steps (the simple rule)** | 1.5397 | **46.90** | 1,148 | **+3.26 [+0.93, +5.62]** |

- Step 534's number is reproduced exactly (43.77, 74.7% opened).
- At a fixed tau, the readout adds little: +1.01 [-0.65, +2.58] at 1.5397, and -0.50 at 1.1048.
- Moving tau from 1.10 to 1.54 adds about +2 points under either readout. The readout matters mainly because the
  synthetic calibration picks a higher tau for first crossing (beta .23) than for GAP (beta .52).
- Step 534's own 200 resamples put tau between 0.87 and 1.53 (5th-95th percentile). The simple tau sits at the top of
  that range. The PB pseudo-metric curve is flat near its maximum (`../syncal_simple_frozen_v1_2026-12-03/CALIBRATION.json`),
  so where tau lands is not well determined.

## Answer 2: on ProcessBench the placebo does as well; on PRMBench the correction carries information

| variant (whole rule refitted) | PB F1 | vs SynCal | vs simple | PRMScore | vs SynCal | vs simple |
|---|---|---|---|---|---|---|
| real position table (the simple candidate) | 46.90 | +3.26 [+0.93, +5.62] | - | 69.03 | +0.12 [-0.05, +0.30] | - |
| trio = noise, 5 seeds | 46.81 to 47.33 | +3.17 to +3.69, all lower bounds > 0 | -0.09 to +0.43, all CIs include 0 | 67.94 to 68.27 | -0.64 to -0.97 | -0.77 to -1.09 |
| zero table (answer-z only) | 44.06 | +0.42 [-2.17, +3.01] | -2.84 [-4.93, -0.95] | 68.48 | -0.43 [-0.61, -0.26] | -0.55 [-0.80, -0.32] |
| no correction (SynCal's head 2) | 42.03 | -1.61 [-4.42, +1.17] | -4.87 [-7.29, -2.48] | 68.91 | 0.00 (SynCal's own flags) | -0.12 [-0.30, +0.05] |

- **ProcessBench: a red flag.** Noise in place of the trio gives the same gain. With noise, L-SML gives the trio about
  zero weight, and the gain stays. So the PB gain does not come from the position correction.
- **The mechanism is the re-weighting of the other channels in the global head.** Weight of `dominant_freq16`: SynCal
  head 2 0.184, zero table 0.206, real table 0.035, noise 0.026. Total digit-channel weight: 0.707, 0.815, 1.069, 1.218.
  The two variants that cut `dominant_freq16` gain about +3; the two that keep it do not. This matches the Step 534 red
  team (`../ssl_corrected_global_score_v1_2026-12-01/RED_TEAM.md`).
- **Dropping the correction and keeping SynCal's head 2 does not work.** Under the simple rule it loses 1.61 on PB.
- **PRMBench: the correction is real but small.** Noise loses 0.6 to 1.0 and the zero table loses 0.43, while the real
  table gains +0.12 (not significant against SynCal). With head 2, the recalibrated tau equals SynCal's frozen tau
  (2.0353), so the calibration reproduces SynCal itself, which is a check of the calibration code.

## What it means

- Promoting the simple rule is defensible as "one global score, one synthetic threshold". It is **not** defensible as
  "the position correction raises ProcessBench F1". On PB the gain comes from a head that de-weights `dominant_freq16`
  and leans on the digit channels, plus a threshold that the calibration does not pin down.
- These checks add 11 scored variants on PB dev and 7 on PRMB dev (the refit check not counted). The look count in any report must include them.
- A head 2 without `dominant_freq16` would be the direct test of the mechanism. It is a new variant and was not run.
