# Placebo puzzle, decisions angle (ProcessBench dev; PRMBench dev briefly)

**Question.** What does the ProcessBench (PB) dev gain of the corrected global score consist of, and does a simple
confound (answer length, subset, early-error position) explain it instead of step-position information?

**Answer in plain words.** The +2.24 F1 gain has two equal halves:

- **(a) Which answers get opened.** +1.12 [-0.13, +2.35]. This is mostly 17 more clean answers left unflagged.
- **(b) Where the first flag lands in answers opened by both arms.** +1.12 [+0.06, +2.24]. Flags leave step 0 and
  step 1. This rescues errors whose first wrong step is 2 to 6, and loses some whose first wrong step is 0 or 1.

The noise placebos reproduce (a) in full and about half of (b). They make the same change as the real table on about
half of the answers the real table changes, and those shared answers carry +1.3 to +1.6 of the +2.24.

Length and subset do not explain the gain. A single step-0 penalty (no table) reproduces (b) but not (a). Noise plus
that penalty is indistinguishable from the real table.

**Scope.** Dev side only. No test array, test label or test metric was read. The only test-side quantity used is the
test step count constant in `run.py`, which advances the noise RNG exactly as `redteam_C/part2_placebo.py` does.

**Which numbers use labels.** Labels come from the replay dev npz, whose equality with the archived loader's dev slice
is recorded in `STAGE2_DEV_CHECK.json` (PASS).

- *Label-using:* every F1, PRMScore, rescued/lost count, gold-step breakdown and answer AUC.
- *Label-free:* thresholds, opened counts, first-flag positions, length correlations, and every size or slope chosen
  for a control.

Every control was designed after looking at this dev decomposition, so all of it is development evidence.

**Parity.**

- SynCal was rebuilt from the raw dev matrix: the head-1 and head-2 L-SML fits, GAP and the fixed tau. Its flags equal
  the frozen ones and F1 = 43.636.
- Real-table arm: the score equals `score_corrected` (max abs difference 0.0), the flags equal `corrected_global`, and
  F1 = 45.874 [CI +0.61, +3.87].
- The zero-table arm and all 10 noise arms reproduce the red team's dev metrics to 1e-9.

## 1. Arms at the matched count (k = 1,143 opened answers)

Column notes:

- **(a) / (b):** a metric-level Shapley split from two hybrids, each keeping the matched count. Ha takes the arm's
  open/closed status with SynCal's first flag where both opened; Hb is the converse. CIs are 2,000 group-bootstrap
  draws (seed 20261118).
- **shared with real:** the Jaccard index of the sets of answers whose prediction changed (random expectation about
  0.07), then the real arm's rescues and losses that the arm shares.

| arm | PB dev F1 | delta vs SynCal [95% CI] | rescued / lost | (a) status [CI] / (b) moved [CI] | shared with real: changed J, rescued, lost |
|---|---|---|---|---|---|
| SynCal | 43.636 | - | - | - | - |
| real table (K=4) | 45.874 | +2.24 [+0.61, +3.87] | 43 / 22 | +1.12 [-0.13, +2.35] / +1.12 [+0.06, +2.24] | - |
| zero table (K=6) | 44.401 | +0.77 [-0.69, +2.17] | 23 / 15 | +0.02 [-1.20, +1.11] / +0.75 [+0.01, +1.58] | 0.48, 17/43, 7/22 |
| noise seed 0, zero table (K=6) | 45.950 | +2.31 [+0.62, +4.05] | 43 / 24 | +1.78 [+0.43, +3.15] / +0.53 [-0.47, +1.67] | 0.51, 25/43, 16/22 |
| noise seed 1, zero table (K=6) | 45.884 | +2.25 [+0.58, +3.98] | 42 / 23 | +1.67 [+0.32, +3.04] / +0.58 [-0.44, +1.71] | 0.51, 25/43, 16/22 |
| noise seed 2, zero table (K=8) | 44.901 | +1.27 [-0.40, +2.95] | 29 / 19 | +0.95 [-0.39, +2.33] / +0.31 [-0.64, +1.28] | 0.40, 15/43, 10/22 |
| noise seed 0, real table (K=7) | 45.729 | +2.09 [+0.22, +3.94] | 40 / 23 | +1.53 [+0.03, +3.05] / +0.57 [-0.47, +1.62] | 0.45, 20/43, 12/22 |
| noise seed 1, real table (K=7) | 45.536 | +1.90 [+0.00, +3.72] | 40 / 23 | +1.48 [-0.02, +2.93] / +0.42 [-0.69, +1.47] | 0.46, 20/43, 12/22 |
| noise seed 2, real table (K=7) | 45.571 | +1.93 [+0.11, +3.70] | 38 / 22 | +1.44 [-0.02, +2.86] / +0.49 [-0.54, +1.53] | 0.46, 19/43, 12/22 |

Seeds 3 and 4 are in `pb_dev_decisions.json`.

**The noise arms fall into three discrete regimes.** These follow the L-SML group count: zero-table seeds 0, 1 and 3
(K=6), zero-table seeds 2 and 4 (K=8), and all real-table seeds (K=7). Within a regime the decisions are nearly
identical (changed-set Jaccard 0.91-0.99). Across regimes the Jaccard is 0.59-0.60. So the 10 noise runs are about
three independent placebo outcomes, not ten.

**Paired real-minus-noise differences (10 noise arms).**

- Total: -0.08 to +0.97. Every CI includes 0.
- (a): -0.67 to +0.19.
- (b): +0.54 to +0.81. All 10 are positive, but every CI includes 0. The share of bootstrap draws <= 0 is 0.03-0.12.

**Real minus zero table:** total +1.47 [+0.07, +2.80], (a) +1.10 [+0.12, +2.08], (b) +0.37 [-0.50, +1.27].

### What the real arm's changes are (label-using; `pb_dev_decisions.json` -> `decomposition`)

- **Status changes (a):**
  - 44 clean answers closed and 27 opened. 21 of the 44 have 2-4 steps; 13 of the 27 have 10 or more.
  - 46 erroneous answers opened and 29 closed.
  - The (a) part splits into +0.85 on clean answers and +0.27 on erroneous ones.
- **Moved first flags (b):**
  - 78 erroneous answers opened in both arms have a moved flag: 58 moved later, 20 earlier.
  - 19 answers that SynCal flagged too early became hits, and 19 moved past the gold step.
- **Gold first-error step:**
  - 36 of the 43 rescues have the first error at step 2-6.
  - 14 of the 22 losses have it at step 0-1. Those gold steps cost -0.97 points; steps 2-6 add +2.35.
- **The noise arms show the same gold-step signature.** Rescues fall at steps 2-6 and losses at steps 0-1.
- **Answer length:** 20 of the 43 rescues are in 7-9-step answers.
- **Subset contributions:** gsm8k +0.69 (all clean answers), math +0.96, olympiadbench +0.41, omnimath +0.19.

**Step 0 is over-flagged (label-using; `dev_extra3.json`).**

- SynCal puts 225 of its 1,143 first flags at step 0. Only 49 of them are hits. 93 are erroneous answers whose first
  error comes later, and 83 are clean answers.
- Only 129 of the 1,095 erroneous answers have their first error at step 0.
- The real arm puts 144 first flags at step 0 (43 hits). The noise arms put 167-187 there, and the zero table 201.
- The dev step-position table explains why: at step 0 the answer-z medians of chosen_surprisal and realized_drv are
  about +1 (+0.99 and +0.97). realized_z is +1.08 at step 1.

**Shared vs specific decisions (`pb_dev_extra.json`, B).**

- The noise arm (seed 0, zero table) makes the same change as the real arm on 154 of the real arm's 254 changed
  answers.
- Those 154 answers carry +1.61 of the real arm's +2.24.
- Applying only the shared changes to SynCal gives +1.63 [+0.21, +2.98] (the opened count is not matched).
- For the real-table-kind noise arms the shared answers carry +1.25 to +1.42. For the K=8 arms and for the zero table
  they carry +0.89 to +0.95.

## 2. Confound controls (matched count, PB dev)

The (a) / (b) columns here are the per-answer attribution. For the arms above it agrees with the Shapley split within
0.02.

| control | PB dev F1 | delta vs SynCal [95% CI] | (a) / (b) | note |
|---|---|---|---|---|
| global score = answer length | 23.727 | -19.91 [-23.59, -16.49] | -19.64 / -0.27 | 20 tie-break seeds, median -19.43 |
| global score = step position | 28.508 | -15.13 [-19.04, -11.36] | -11.81 / -3.32 | median -14.65 |
| global score = minus step position | 15.735 | -27.90 [-31.54, -24.46] | -27.14 / -0.76 | median -27.97 |
| original, answer length regressed out per step | 43.111 | -0.52 [-1.71, +0.67] | -0.91 / +0.39 | 14 exact-length buckets |
| real arm, answer length regressed out per step | 45.518 | +1.88 [+0.30, +3.53] | +1.10 / +0.78 | gain survives |
| original + length term (answer-max/length Spearman matched to the real arm's 0.25) | 42.988 | -0.65 [-2.10, +0.70] | -0.93 / +0.28 | beta 0.16 SD |
| real arm, count matched per length quintile | 46.136 | +2.50 [+1.12, +4.01] | +1.34 / +1.16 | +0.26 vs unstratified |
| real arm, count matched per subset | 45.245 | +1.61 [+0.24, +3.02] | +0.99 / +0.62 | -0.63 vs unstratified |
| real arm, count matched per subset x length | 45.624 | +1.99 [+0.69, +3.43] | +1.19 / +0.80 | |
| original, position-centered | 43.404 | -0.23 [-1.28, +0.68] | -0.08 / -0.15 | |
| original + linear position trend (mean first flag matched to the real arm's 3.12) | 44.131 | +0.50 [-0.91, +1.94] | -0.15 / +0.64 | gamma 0.61 SD |
| original + step-0 penalty (step-0 first flags matched to 144) | 44.330 | +0.69 [-0.56, +1.97] | -0.41 / +1.11 [+0.35, +1.94] | delta 0.31 SD |

- **Stratified counts, placebos:** with the count matched per length quintile, the noise arms give +1.49 to +2.82 and
  the zero table +1.03. Per subset they give +1.93 to +2.93; per subset x length, +1.62 to +2.47.
- **Noise plus the step-0 penalty** (`pb_dev_extra2.json`, E): +2.05 to +2.63 in all 10 noise arms. The difference vs
  the real arm is -0.19 to +0.39, and every CI includes 0. The zero table plus the penalty gives +1.78 [+0.29, +3.19].
- **Size of the step-0 penalty** (F, descriptive; nothing selected): penalties of 0.1, 0.2, 0.3, 0.4, 0.5, 0.75 and
  1.0 SD give -0.02, +0.37, +0.83, +0.95, +1.65, +0.83 and +0.91.
- **Re-ranking vs re-weighting inside the real arm** (D; approximate, because it splices RankGauss values from two
  reference pools):
  - SynCal weights on the corrected RankGauss give +0.97, with (b) +0.91.
  - The real-arm weights on the uncorrected RankGauss give +0.74, with (a) +0.65.
  - Undoing the re-ranking at steps 0-1 costs -1.58 [-2.57, -0.65] vs the real arm.

## 3. Channel contributions (real arm vs SynCal; RankGauss x weight in units of each arm's score SD)

From `pb_dev_decisions.json` -> `channels`.

- **Rescued answers that SynCal flagged too early (19).**
  - At SynCal's early flag, the margin over the threshold fell by 0.36 SD.
  - The drop is realized_drv -0.13 and chosen_surprisal -0.10. Almost all of it (-0.24 of -0.27) is the re-ranking of
    the corrected columns.
  - In the seed-0 noise arm the same early flags fall by -0.36 SD through re-weighting: realized_drv -0.18,
    chosen_surprisal -0.15, realized_z -0.06.
- **Rescued answers that SynCal left closed (17).** At the gold step the margin rose by +0.30 SD. The rise comes from
  chosen_surprisal +0.12 and realized_drv +0.10 (re-ranking) and from the digit channels, about +0.06 each
  (re-weighting).
- **Lost answers (22).** At the gold step the margin fell by 0.28 SD: realized_drv -0.06, logprob_margin -0.03,
  chosen_surprisal -0.03.
- **dominant_freq16 barely moves these decisions.** Its weight falls from 0.18 to 0.03, but its contribution changes
  by only -0.01 at the gold steps of rescued answers and -0.02 at those of lost answers.

## 4. PRMBench dev (brief, `prmb_dev_brief.json`, `dev_extra3.json`)

- **Arms:** real table -0.25 [-0.43, -0.08], zero table -0.28 [-0.45, -0.12], noise -0.42 to -1.46.
- **Noise changes different flags.** The noise arms change 2.6 to 4 times as many flags as the real table, and the
  overlap with the real arm's added flags is only Jaccard 0.10-0.15. They move flags from error steps to valid ones
  (seed 0: 76 fewer flags on error steps, 42 more on valid steps).
- **Count matched per length quintile:** real -0.04 [-0.20, +0.11]; noise -0.35 to -1.45.
- **The step-0 penalty is neutral on PRMBench.** Sized to the real arm's 81 step-0 flags, it gives +0.03
  [-0.01, +0.07] on the original score. The noise arms with the penalty still lose (-0.61 and -0.74).

## 5. Established, association only, not done

**Established on dev:**

- The two-part decomposition and its CIs. The arithmetic is exact: per-answer contributions sum to each delta within
  1e-9.
- The placebos reproduce part (a) and share most of the gain-carrying decisions.
- Neither length nor subset explains the gain: matching the opened count inside each length quintile or subset keeps
  it.
- A one-number step-0 penalty reproduces part (b). With a placebo arm it reaches the real table's F1.

**Association only:**

- The real table's extra (b) over the noise arms (+0.54 to +0.81; every CI includes 0; about three independent
  regimes).
- The higher answer-max/length correlation of the corrected score (0.07 -> 0.25). It does not drive the gain:
  injecting it into the original score hurts.
- The channel-level attributions.

**Not done:**

- No test-side check. That is forbidden here, so every number above is retrospective development evidence.
- The step-0 penalty is a post-hoc control, not a candidate.
- The weights and groups themselves are studied by the other agents.

## Files

- `dlib.py`: shared helpers (data, arms, decomposition, overlap).
- `run_decisions.py`: arms, decomposition, overlap, controls, channels, PRMBench brief.
- `run_extra.py`: paired real-minus-placebo, shared vs specific decisions, step-0 penalty, re-ranking splices.
- `run_extra2.py`: placebo plus step-0 penalty, and the penalty-size sweep.
- `run_extra3.py`: step-0 flag kinds; PRMBench step-0 penalty.
- `make_tables.py`: prints the tables above from the JSON.
- Outputs: `pb_dev_decisions.json`, `pb_dev_extra.json`, `pb_dev_extra2.json`, `dev_extra3.json`,
  `prmb_dev_brief.json`.
- Logs: `*.log`.

Run with `.venv/bin/python -B <script>`. The whole set takes about 1 minute on CPU.
