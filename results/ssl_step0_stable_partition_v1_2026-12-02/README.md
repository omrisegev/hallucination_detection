# SynCal-step0-stable-v1: dev result (Stage B2, 2026-12-02)

**What happened.** We scored the new global head once, against frozen SynCal. The new head has a channel grouping that stays the same under resampling, plus a label-free correction at step 0 of three surprise channels. It gained +0.46 ProcessBench F1, too uncertain to count, and it did not lose on PRMBench.

**The number that matters.** ProcessBench F1, new head minus frozen SynCal, with both opening the same 1,143 answers:
- The gain is **+0.46, 95% CI [-0.86, +1.69]**, and 22.9% of the 2,000 bootstrap draws are at or below 0.
- To pass, the lower bound had to be above 0 (strict), or fewer than 5% of the draws at or below 0 (one-sided).
- **Both verdicts fail.** The failure is on ProcessBench only.

**Next.** Omri decides. No arm, constant or endpoint changed after scoring, and the test side stays closed. These are development numbers on data already inspected, so they are never to be reported as confirmed.

**Sources.**
- Every number below comes from `B2_SCORES.json`:
  - ProcessBench (PB): 1,695 dev answers (12,703 steps) in 1,423 question groups;
  - PRMBench (PRMB): 3,499 dev answers (47,593 steps) in 354 groups.
- Intervals use a paired question-group bootstrap: 2,000 draws, seed 20261118.
- "Share" is the share of draws at or below 0, unless the row names another bar.

## The arms

| id | what it is |
| --- | --- |
| C | **the candidate**: consensus grouping, the step-0 correction of channels 2, 11 and 12, and weights refitted |
| R1 | frozen SynCal (the reference) |
| S1 | consensus grouping, no step-0 correction |
| S2 | SynCal's own weights, with the step-0 correction |
| R2 | the Step 534 recipe (SynCal-corrected-global-v1) |
| R3 / R3b | a plain mean of the 16 channels, with / without the correction |
| P1-last / P1-step1 | placebo: the same correction applied at each answer's last step / at step 1 |
| P2 | placebo: 20 random groupings with the consensus group sizes |
| P3 | placebo: the three surprise channels replaced by noise (5 seeds) |

## Primary endpoint and non-inferiority

| | C | R1 | C - R1 | 95% CI | share at or below the bar | strict | one-sided |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PB F1, 1,143 answers opened | 44.10 | 43.64 | **+0.46** | [-0.86, +1.69] | 22.9% at or below 0 | fail | fail |
| PRMScore, 5,444 steps flagged (margin -0.50) | 68.95 | 68.91 | **+0.04** | [-0.01, +0.09] | 0.0% at or below -0.50 | pass | pass |
| **Overall** | | | | | | **fail** | **fail** |

## Secondary contrasts (reported, no verdict)

| contrast | PB F1 | PRMScore |
| --- | --- | --- |
| **C vs S1**: the step-0 effect under the consensus grouping | +0.92 [-0.27, +2.10], share 5.7% | +0.04 [-0.01, +0.09], share 4.5% |
| **S2 vs R1**: the step-0 effect with SynCal's grouping and weights | +0.36 [-0.77, +1.43], share 25.8% | +0.03 [-0.01, +0.07], share 7.9% |
| S1 vs R1: the grouping change alone (its -0.46 was disclosed in advance) | -0.46 [-1.23, +0.36], share 87.3% | 0.00 (identical flags) |
| C vs P1-last | +1.78 [+0.46, +3.05], share 0.5% | -0.03 [-0.13, +0.07], share 69.4% |
| C vs P1-step1 | +0.57 [-0.87, +1.90], share 20.0% | +0.02 [-0.07, +0.11], share 34.2% |
| C vs P3, 5 seeds | -1.64 to -1.85; every upper bound below 0 (seed 0: -1.85 [-3.54, -0.19]) | +0.80 to +0.83; every lower bound above 0 (seed 0: +0.83 [+0.55, +1.14]) |
| C's rank among C and the 20 P2 groupings (1 = best) | **20 of 21** (P2 median 44.45, range 43.01-44.87) | 2 of 21 (P2 median 68.62, range 67.91-68.97) |
| C vs R2 | -1.78 [-3.25, -0.32], share 99.5% | +0.29 [+0.11, +0.48], share 0.1% |
| C vs R3 | +0.03 [-1.63, +1.74], share 49.5% | +0.88 [+0.54, +1.20], share 0.0% |
| R3 vs R3b | +1.74 [+0.78, +2.75], share 0.1% | +0.03 [-0.02, +0.07], share 9.8% |

**What these rows say.**
- **The step-0 correction moves PB.**
  - Under the consensus grouping it adds +0.92 (C vs S1).
  - The grouping change itself costs -0.46, so the net gain over SynCal is +0.46.
  - It also lifts the plain mean by +1.74 (R3 vs R3b).
- **Where the correction sits matters, but only partly.**
  - At the last step instead of step 0 it costs 1.78 on PB.
  - Step 0 and step 1 cannot be told apart (+0.57; the CI includes 0).
- **Noise in place of the trio scores higher on PB but lower on PRMB.**
  - It is about 1.8 F1 higher on PB and about 0.8 PRMScore lower on PRMB.
  - This is the same trade-off Step 535 found.
- **The consensus grouping does not help PB.**
  - 19 of 20 random groupings of the same sizes score higher. The grouping is a stability fix, not a PB gain.
  - On PRMB it ranks 2 of 21.
- **On PB the plain mean with the correction (R3) matches C.** On PRMB, C is higher by +0.88.
- **The Step 534 recipe (R2) stays higher on PB by 1.78.** C is higher on PRMB by 0.29.

## PB breakdown

All 1,695 PB dev answers; 1,143 opened in every row. Per-subset F1 is over gsm8k 201, math 501, olympiadbench 492 and
omnimath 501 answers.

| arm | F1 | exact first-error hits | clean answers left unflagged | step-0 first flags (exact) | gsm8k | math | olympiadbench | omnimath |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | 43.64 | 350 | 358 | 225 (49) | 57.22 | 44.19 | 34.09 | 39.05 |
| **C** | **44.10** | **354** | **364** | **159 (42)** | 57.32 | 45.00 | 34.38 | 39.68 |
| S1 | 43.18 | 344 | 358 | 223 (48) | 57.22 | 43.62 | 33.28 | 38.60 |
| S2 | 44.00 | 355 | 363 | 176 (43) | 56.76 | 44.30 | 35.31 | 39.62 |
| R2 | 45.87 | 371 | 375 | 144 (43) | 59.96 | 48.01 | 35.71 | 39.80 |
| R3 | 44.07 | 364 | 359 | 175 (45) | 54.55 | 46.90 | 35.75 | 39.08 |
| P3, seed 0 | 45.95 | 369 | 380 | 169 (45) | 59.96 | 48.31 | 34.83 | 40.70 |

- C has 66 fewer first flags at step 0 than SynCal (225 -> 159). The exact hits among them fall from 49 to 42.
- The net change is +4 exact hits and +6 clean answers left unflagged. C is above SynCal in all four subsets.

## Stability endpoint

The source is 200 refits of each procedure on question-group resamples (`FROZEN_<bench>_stability.npz`), each scored on the full dev pool. This is a stability diagnostic, not a confidence interval, because the scored pool contains the resampled answers.

| | SynCal's procedure (free grouping rule) | C's procedure (consensus + correction) |
| --- | --- | --- |
| PB F1, 5% / 50% / 95% (sd) | 42.92 / 43.26 / 43.93 (0.31) | 43.79 / 44.04 / 44.42 (0.18) |
| PB: same grouping as on full dev; mean adjusted Rand index | 17.5%; 0.775 | 82.0%; 0.937 |
| PB step-0 first flags, 5% / 50% / 95% | 213 / 223 / 227 | 158 / 159 / 174 |
| PRMScore, 5% / 50% / 95% (sd) | 68.83 / 68.91 / 68.97 (0.044) | 68.90 / 68.96 / 69.02 (0.035) |
| PRMB: same grouping; mean adjusted Rand index | 93.5%; 0.994 | 95.0%; 0.995 |

On PRMB, 2 of SynCal's 200 refits tie at the threshold and flag 5,443 steps instead of 5,444. They are scored as frozen,
as `PROTOCOL.md` declares.

## Cross-fitted secondary

Two folds by question group. Each fold is fitted on the other, then scored at frozen SynCal's count within the fold. The contrast is over all dev answers after the folds are combined.

| | C | SynCal refit | difference |
| --- | --- | --- | --- |
| PB F1 | 44.10 | 43.17 | +0.93 [-0.21, +2.06], share 6.0% |
| PRMScore | 68.97 | 68.89 | +0.08 [+0.03, +0.14], share 0.2% |

The free rule picked the consensus grouping in all four training folds, so here the SynCal refit equals S1.

## Secondary operating point (rule C's prefix recalibration; counts not matched)

| arm | PB F1 (answers opened) | vs R1 | PRMScore (steps flagged) | vs R1 |
| --- | --- | --- | --- | --- |
| C | 44.99 (1,068) | +1.35 [-0.17, +2.84], share 4.2% | 69.17 (5,677) | +0.26 [+0.13, +0.40], share 0.0% |
| S1 | 43.50 (1,087) | -0.14 [-1.21, +0.84], share 58.6% | 68.91 (5,444) | 0.00 (identical to R1) |
| S2 | 44.21 (1,135) | +0.57 [-0.54, +1.64], share 14.8% | 69.02 (5,526) | +0.11 [+0.03, +0.19], share 0.4% |

- **C's PB gain here comes with 75 fewer opened answers.** Clean answers left unflagged rise (394 vs 358) while exact hits fall (349 vs 350).
- **This point has a known bias.** The prefixes stop at step k, which over-represents early steps.
- **No verdict is declared for this row.**

## Integrity

- **Hashes.** `FREEZE.json` (`0e2b9df9…`) was checked first: all 38 of its hashes match.
- **Labels.** The dev labels were read once per benchmark, through the dev replay npz.
- **Parity before any new arm.** R1 and R2 reproduced their Stage A values exactly:
  - R1: 43.636 PB / 68.910 PRMB;
  - R2: 45.874 / 68.661;
  - R2 vs R1: +2.24 [+0.61, +3.87] PB and -0.25 [-0.43, -0.08] PRMB.
- **The scoring code was tested first on synthetic labels.** That run read no real label. There was one real run.
- **Files.**
  - `stageB2_score.py`: sha256 `ede269448f19790933576407278125970793366d5fa1572d9358ca515ec8e124`;
  - `B2_SCORES.json`: `020ab40bd68c87b8375d2256a69dac940353b88becbe824578a9504a05b46628`;
  - `stageB2_score.log`.
- **Disclosures.**
  - The step-0 rule was chosen after Step 535's label-using diagnostics, and it is specific to three channels.
  - The consensus grouping's -0.46 on PB was disclosed before scoring.
- **Earlier records.** `STAGE_A.md`, `STAGE_B1.md` and `PROTOCOL.md`.

## Independent checks (Claude, own scripts)

These were recomputed outside the agent's code, dev only. The scripts are in the session scratchpad:
`verify/check_step0_freeze.py` (no labels) and `verify/check_step0_scores.py`. Everything below matches the agent:

- **The freeze (no labels).**
  - A from-scratch fixed-partition L-SML: within-group leading eigenvectors, then cross weights. It reproduces
    SynCal's frozen weights to 7e-16 (PB) and 4e-15 (PRMB).
  - The trio deltas match exactly.
  - Every arm's score matches to 2e-14 for C, S1, S2, R3, R3b, P1-last and P1-step1: its threshold, flags and step-0
    first-flag count at the matched count.
  - All 16 file hashes in `FREEZE.json` match.
- **The scores (dev labels from the replay npz).**
  - My own PB F1, PRMScore and weighted question-group bootstrap use the published draw: `default_rng(20261118)`,
    2,000 draws.
  - They reproduce C - R1 (+0.460 [-0.858, +1.693], share 0.2285; PRMB +0.040 [-0.005, +0.088]) and every secondary
    contrast listed above.
  - C's rank among the 20 random partitions also matches: 20 of 21 on PB and 2 of 21 on PRMB.

**Not rechecked:** the 200 stability refits and the consensus resampling itself. I took their frozen outputs as given.
