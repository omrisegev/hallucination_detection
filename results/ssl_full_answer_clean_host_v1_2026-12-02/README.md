# Full-answer clean-host calibration: Stage B result (dev only)

**What happened.** Stage B ran once on the dev labels (`study.py --real`, 99.7 s, exit 0).
- Choosing the clean hosts by label (the oracle) passed the declared value test in 1 of 4 benchmark x score cells:
  PRMBench with the corrected score.
- In every cell, the full-answer design scored below the prefix incumbent, even with the oracle's hosts.

**The key number.** PRMBench, corrected score, cross-fitted:
- Oracle hosts score 66.92 PRMScore, against 65.97 for all hosts: +0.95, CI [+0.70, +1.25].
- Only 1 of 50 random host sets of the same size reached 66.92.
- On the same answers, the prefix incumbent scores 68.94, so the oracle is 2.02 points below it (CI [-2.45, -1.61]).
- Higher is better. The label-optimal threshold (the ceiling) reaches 69.05.

**What it suggests.**
- On PRMBench, clean hosts move the full-answer threshold in the right direction.
- But on PRMBench, `full_all` sits 3.0 to 3.7 points below the prefix incumbent, and even oracle hosts do not close
  that gap.
- The label-free host rule (Stage B2) adds only +0.17 points.
- On ProcessBench, nothing passes.
- Omri decides which verdict applies. In this run, the strict and the one-sided verdicts agree in every cell.

**Sources and N.**
- **Numbers:** `RESULT.json`, written by `study.py --real` (run once; log in `logs/real_run.log`). The read-only
  `report.py` formats it; its full output is at the end of this file.
- **Code and protocol:** `PROTOCOL.md` with Amendment 1, in commit ce6e134d, tag `fullanswer-cleanhost-stageA2`.
  Before running, `study.py` checked the hash chain from GATES.json through AMENDMENT_1.json to itself.
- **ProcessBench (PB):**
  - 1,695 dev answers in 1,423 question groups.
  - 2,111 full-answer pairs, of which 748 have a truly clean parent (355 / 393 by fold).
  - Metric: official F1, in points.
- **PRMBench (PRMB):**
  - 3,499 dev answers in 354 question groups.
  - 6,907 pairs, of which 928 have a truly clean parent (469 / 459 by fold).
  - Metric: PRMScore, in points.
- **Draws and CIs:**
  - Every control arm uses 50 draws of the oracle's size.
  - CIs come from a 2,000-draw question-group bootstrap. "share <= 0" is the one-sided share of bootstrap
    differences that are <= 0.
  - The corrected score takes the median of 200 parent-bootstrap calibrations; the original score uses a single
    calibration.

## Value criterion, cross-fitted (primary)

The criterion needs (a), (b) and (c) together.

| cell | full_all | full_clean (oracle) | (a) oracle - all [95% CI], share <= 0 | random median / 95th pct | (b) oracle above the 95th pct? (draws >= oracle) | (c) oracle - random at its median tau [CI], share <= 0 | strict / one-sided |
|---|---|---|---|---|---|---|---|
| PB, original | 42.15 | 43.63 | +1.47 [-0.60, +3.45], 0.0885 | 42.35 / 43.80 | no (5 / 50) | +1.34 [-0.72, +3.37], 0.1155 | fail / fail |
| PB, corrected | 43.46 | 43.62 | +0.16 [-2.43, +2.61], 0.4785 | 43.29 / 45.35 | no (14 / 50) | -0.16 [-2.77, +2.31], 0.5765 | fail / fail |
| PRMB, original | 65.32 | 66.85 | +1.53 [+1.20, +1.88], 0.0000 | 65.44 / 67.50 | no (6 / 50) | +1.35 [+1.06, +1.65], 0.0000 | fail / fail |
| PRMB, corrected | 65.97 | 66.92 | +0.95 [+0.70, +1.25], 0.0000 | 65.46 / 66.71 | **yes (1 / 50)** | +1.33 [+1.02, +1.66], 0.0000 | **pass / pass** |

References on the same answers, cross-fitted:

| cell | random_matched (length) at median tau | random_matched_k (error step) at median tau | prefix incumbent | ceiling | oracle - prefix [CI] | full_all - prefix [CI] |
|---|---|---|---|---|---|---|
| PB, original | 43.00 | 42.98 | 43.85 | 43.44 | -0.22 [-1.02, +0.56] | -1.69 [-3.61, +0.18] |
| PB, corrected | 43.67 | 43.60 | 44.81 | 45.52 | -1.19 [-1.97, -0.50] | -1.35 [-3.81, +1.04] |
| PRMB, original | 65.40 | 65.65 | 69.04 | 69.14 | -2.19 [-2.62, -1.77] | -3.72 [-4.25, -3.17] |
| PRMB, corrected | 65.25 | 65.52 | 68.94 | 69.05 | -2.02 [-2.45, -1.61] | -2.97 [-3.55, -2.44] |

The cross-fitted ceiling applies each fold's best tau to the other fold, so it is not an upper bound: on PB with the
original score, the prefix incumbent beats it (43.85 vs 43.44).

## In-sample (secondary)

| cell | full_all | full_clean | (a) [CI], share <= 0 | random median / 95th pct (draws >= oracle) | (c) [CI], share <= 0 | strict / one-sided |
|---|---|---|---|---|---|---|
| PB, original | 43.11 | 43.53 | +0.42 [-1.39, +2.19], 0.3550 | 42.91 / 43.97 (17 / 50) | +0.62 [-1.16, +2.40], 0.2820 | fail / fail |
| PB, corrected | 45.74 | 43.11 | -2.63 [-4.81, -0.50], 0.9920 | 43.36 / 45.83 (32 / 50) | -0.19 [-2.84, +2.47], 0.5665 | fail / fail |
| PRMB, original | 65.83 | 67.58 | +1.75 [+1.44, +2.08], 0.0000 | 65.70 / 67.27 (2 / 50) | +1.83 [+1.49, +2.17], 0.0000 | pass / pass |
| PRMB, corrected | 65.88 | 66.69 | +0.81 [+0.58, +1.05], 0.0000 | 65.79 / 67.17 (8 / 50) | +0.88 [+0.64, +1.13], 0.0000 | fail / fail |

The two PRMB cells swap between modes:
- The original score passes only in-sample; the corrected score passes only cross-fitted.
- Test (b) sits near its edge in both cells and both modes: 1 to 8 of the 50 draws reach the oracle.

## PRMBench convention b (sensitivity)

| score | mode | full_all | full_clean | oracle - all [CI], share <= 0 |
|---|---|---|---|---|
| original | cross-fitted | 67.43 | 67.50 | +0.07 [-0.07, +0.21], 0.1455 |
| original | in-sample | 67.12 | 67.58 | +0.47 [+0.31, +0.63], 0.0000 |
| corrected | cross-fitted | 66.82 | 67.66 | +0.84 [+0.58, +1.12], 0.0000 |
| corrected | in-sample | 66.66 | 68.23 | +1.57 [+1.25, +1.91], 0.0000 |

- Convention b lowers `full_all`'s tau and raises its score.
- Even so, every arm stays below the prefix incumbent: 69.04 / 68.94 cross-fitted and 68.91 / 69.09 in-sample.
- With the original score cross-fitted, the oracle's advantage disappears (+0.07).

## Composition and contamination (label-using)

The table below is cross-fitted; a draw's selection there is the union of its two fold selections.
- The composition does not depend on the score.
- The in-sample composition differs by at most about a point; it is in the full tables below.
- Control rows give the median over 50 draws, with the 5-95% range.

| arm | PB pairs | PB parent truly clean | PB k <= 1 | PB median k/n | PRMB pairs | PRMB parent truly clean | PRMB k <= 1 | PRMB median k/n |
|---|---|---|---|---|---|---|---|---|
| full_clean | 748 | 100% | 19.9% | 0.50 | 928 | 100% | 9.3% | 0.50 |
| full_all | 2,111 | 35.4% | 18.6% | 0.50 | 6,907 | 13.4% | 10.8% | 0.50 |
| random | 748 | 36.0% [33.0, 37.7] | 18.4% [17.2, 20.5] | 0.50 | 928 | 13.3% [11.9, 14.6] | 10.9% [9.1, 12.4] | 0.50 |
| random_matched | 748 | 39.0% [37.2, 40.9] | 20.3% [19.0, 22.3] | 0.50 | 928 | 13.3% [12.3, 15.0] | 10.4% [9.2, 11.5] | 0.50 |
| random_matched_k | 748 | 38.6% [36.0, 40.7] | 21.1% [19.8, 22.5] | 0.50 | 928 | 13.4% [12.0, 14.6] | 9.7% [8.3, 10.7] | 0.50 |

- **k <= 1 is not matched exactly** because the matched controls' lowest k stratum is k <= 2.
- **Contamination of all pairs:** the parent has a real error in 64.6% of the 2,111 PB pairs and 86.6% of the 6,907
  PRMB pairs.
- **Wrong pseudo labels:** a child's pseudo label is wrong when its real first error comes before k, because it
  inherits the parent's earlier error. This holds for 37.8% of PB pairs and 38.3% of PRMB pairs.

## Stage B2 (label-free host rule): PRMB, corrected score only

B2 ran here because this is where the oracle passed. The rule keeps the pairs whose parent has no stage-1 flag. This is
a first feasibility look, not a candidate.
- **In-sample:**
  - The rule keeps 2,374 pairs, 27.3% of them truly clean, against 13.4% over all pairs.
  - tau2 is 3.0466, almost equal to tau1 at 3.0471, so the PRMScore stays at 65.88, the same as `full_all`.
- **Cross-fitted:**
  - It keeps 1,103 / 1,245 pairs by fold, 28.4% / 26.3% truly clean.
  - PRMScore is 66.14, against 65.97 for `full_all` and 66.92 for the oracle.
  - The protocol declares no paired CI for B2.

## Distance to the label optimum and opened share (descriptive)

- **PRMB: the full-answer tau sits far above the label optimum.**
  - In-sample, tau - tau* for `full_all` is +1.21 with the original score and +1.26 with the corrected score.
  - For the prefix incumbent it is +0.22 and +0.02.
  - So `full_all` opens only 64.1% / 65.4% of the answers, against 85.5% / 87.3% at the ceiling.
- **PB, corrected score: the full design removes the over-opening.**
  - `full_all` opens 61.5% of the answers in-sample (58.4% cross-fitted).
  - The prefix incumbent opens 74.7%, and the ceiling 66.0%.
  - Oracle hosts bring the over-opening back: 75.8% / 75.0%.
- **PB, corrected score, `full_all` in-sample (a label-free transductive arm).**
  - It scores 45.74 against the prefix's 43.77: +1.97 [-0.16, +4.08], share <= 0 = 0.034.
  - Cross-fitted, the same comparison gives -1.35 [-3.81, +1.04], because the two folds calibrate differently: tau
    1.77 / 2.14, against 1.80 in-sample.
  - This is secondary, outside the criterion, and development evidence only.

## Caveat: contrasts (a) and (c) hold tau fixed

- **Why they can mislead.** The paired CIs resample answers while each arm's tau stays fixed. So they leave out how
  much tau would move with a different set of hosts.
- **Dry run.** With random synthetic labels (`logs/DRY_RUN.json`, 3 draws per arm), 11 of 24 control contrasts still
  excluded 0.
- **Real run.** The PRMB original cell shows the same thing: (a) and (c) exclude 0 by a wide margin, yet 6 of 50 random
  draws match or beat the oracle.
- **The guard.** Criterion (b), above the 95th percentile of the 50 random draws, protects against this.
- **Matched controls.** These are descriptive and outside the criterion. Against each of them, the passing cell's
  oracle sits at about the 94th percentile: 3 of 50 draws reach it.

## Scope

- Dev only. I opened no test file or test label.
- The oracle uses labels by design.
- Every number is development evidence on data already inspected, not confirmation.
- Stage B ran once, with code, seeds and arms fixed beforehand. `report.py` was written and tested on the synthetic dry
  run before I saw any real number.

## Independent checks (Claude, own scripts)

These were recomputed outside the agent's code. The inputs were the frozen real dev arrays, `out/PAIRS_<bench>.npz` and
the dev replay labels, dev only. The scripts are in the session scratchpad: `verify/check_full_answer.py` (Stage A, no
labels) and `verify/check_full_answer_stageB.py`. They use their own folds, rule-C beta search with pair multiplicity,
parent-bootstrap median, PB F1 and PRMScore. Everything below matches the agent:

- **Stage A taus (no labels).** PB original 1.81046, opening 58.9% of answers. PRMB original 3.02746 (convention a)
  and 2.72216 (convention b).
- **Original score.** All 12 metrics and their taus match: `full_all`, `full_clean` and the prefix incumbent, in both
  modes. Cross-fitted, for example: PB 42.15 / 43.63 / 43.85, PRMB 65.32 / 66.85 / 69.04.
- **Corrected score (median of 200 parent-bootstrap calibrations).** `full_all` and `full_clean` match in both modes:
  - PB: 43.46 / 43.62 cross-fitted, 45.74 / 43.11 in-sample;
  - PRMB: 65.97 / 66.92 cross-fitted, 65.88 / 66.69 in-sample.
- **Criterion (b) in the passing cell.** My 50 random draws equal the agent's to 5e-4, which is print rounding. Their
  median is 65.46, the 95th percentile 66.71, and 1 of 50 reaches 66.92.

**Not rechecked:**
- building the pairs from the child pools (the agent's gates 3 and 4 cover it);
- the two matched controls;
- convention b;
- B2;
- the paired CIs.

---

# Full tables (`report.py` output from `RESULT.json`)

Source: `RESULT.json`. Scope: Stage B: dev only, label-using oracle diagnostics; development evidence on already-inspected data. Draws: 50 per control arm; 200 parent-bootstrap calibrations per corrected-score call; run time 99.7 s.
Provenance: protocol sha256 065a0864ecbe (gated 537443c23396), AMENDMENT_1.json 581a6915ebfd, study.py 03a3a53884ee.

## PB: 1695 dev answers (842 / 853 by fold), 1423 question groups, 2111 full-answer pairs; metric F1
Strata: length edges [5.0, 6.0, 8.0, 10.0] (38 strata); k edges [2.0, 3.0, 4.0, 6.0] (40 strata).

### PB, original score (single calibration)

| arm | cross-fitted F1 (primary) | opened | tau (fold 0 / fold 1) | in-sample F1 | opened | tau |
|---|---|---|---|---|---|---|
| full_all | 42.15 | 55.9% | 1.8852 / 2.0641 | 43.11 | 58.9% | 1.8105 |
| full_clean (oracle) | 43.63 | 69.2% | 1.4545 / 1.2293 | 43.53 | 68.8% | 1.3353 |
| random: median of draws [5-95%] | 42.35 [39.98, 43.80] | 55.8% | | 42.91 [42.13, 43.97] | 58.6% | |
| random at its median tau | 42.28 | 56.1% | 1.8731 / 2.0554 | 42.91 | 58.6% | 1.8296 |
| random_matched (length) at median tau | 43.00 | 58.0% | 1.7576 / 2.0309 | 42.76 | 58.3% | 1.8442 |
| random_matched_k (error step) at median tau | 42.98 | 58.1% | 1.7614 / 2.0271 | 42.91 | 58.6% | 1.8306 |
| prefix incumbent | 43.85 | 66.6% | 1.5127 / 1.3981 | 43.64 | 67.4% | 1.4024 |
| ceiling (label-optimal tau) | 43.44 | 61.7% | 1.6654 / 1.7736 | 44.28 | 61.8% | 1.6989 |

- **cross-fitted (primary):** (a) full_clean - full_all +1.47 [-0.60, +3.45], share <= 0 = 0.0885; (c) full_clean - random at median tau +1.34 [-0.72, +3.37], share <= 0 = 0.1155; (b) full_clean above the random 95th percentile: False (share of draws >= full_clean 0.10). Verdicts: strict False, one-sided False.
  Secondary: vs random_matched +0.63 [-1.23, +2.44], share <= 0 = 0.2810; vs random_matched_k +0.65 [-1.19, +2.46], share <= 0 = 0.2765; full_all - prefix -1.69 [-3.61, +0.18], share <= 0 = 0.9605; full_clean - prefix -0.22 [-1.02, +0.56], share <= 0 = 0.7135; ceiling - full_all +1.28 [-0.07, +2.78], share <= 0 = 0.0320.
- **in-sample:** (a) full_clean - full_all +0.42 [-1.39, +2.19], share <= 0 = 0.3550; (c) full_clean - random at median tau +0.62 [-1.16, +2.40], share <= 0 = 0.2820; (b) full_clean above the random 95th percentile: False (share of draws >= full_clean 0.34). Verdicts: strict False, one-sided False.
  Secondary: vs random_matched +0.77 [-1.02, +2.53], share <= 0 = 0.2330; vs random_matched_k +0.62 [-1.16, +2.40], share <= 0 = 0.2820; full_all - prefix -0.53 [-2.18, +1.18], share <= 0 = 0.6950; full_clean - prefix -0.10 [-0.68, +0.51], share <= 0 = 0.6690; ceiling - full_all +1.17 [+0.28, +2.19], share <= 0 = 0.0025.
- In-sample, the other procedure: full_all 42.24 (tau 1.8758), full_clean 43.52 (tau 1.3407).

### PB, corrected score (median of parent-bootstrap calibrations)

| arm | cross-fitted F1 (primary) | opened | tau (fold 0 / fold 1) | in-sample F1 | opened | tau |
|---|---|---|---|---|---|---|
| full_all | 43.46 | 58.4% | 1.7729 / 2.1442 | 45.74 | 61.5% | 1.7980 |
| full_clean (oracle) | 43.62 | 75.0% | 1.0217 / 1.1864 | 43.11 | 75.8% | 1.0491 |
| random: median of draws [5-95%] | 43.29 [41.99, 45.35] | 58.2% | | 43.36 [41.80, 45.83] | 57.0% | |
| random at its median tau | 43.78 | 58.2% | 1.7973 / 2.1506 | 43.31 | 56.9% | 2.0443 |
| random_matched (length) at median tau | 43.67 | 58.8% | 1.7479 / 2.1517 | 44.20 | 58.5% | 1.9756 |
| random_matched_k (error step) at median tau | 43.60 | 58.6% | 1.7652 / 2.1423 | 44.29 | 59.5% | 1.9068 |
| prefix incumbent | 44.81 | 73.4% | 1.2049 / 1.1327 | 43.77 | 74.7% | 1.1048 |
| ceiling (label-optimal tau) | 45.52 | 68.2% | 1.4433 / 1.5638 | 45.92 | 66.0% | 1.5991 |

- **cross-fitted (primary):** (a) full_clean - full_all +0.16 [-2.43, +2.61], share <= 0 = 0.4785; (c) full_clean - random at median tau -0.16 [-2.77, +2.31], share <= 0 = 0.5765; (b) full_clean above the random 95th percentile: False (share of draws >= full_clean 0.28). Verdicts: strict False, one-sided False.
  Secondary: vs random_matched -0.06 [-2.60, +2.41], share <= 0 = 0.5400; vs random_matched_k +0.02 [-2.57, +2.44], share <= 0 = 0.5155; full_all - prefix -1.35 [-3.81, +1.04], share <= 0 = 0.8495; full_clean - prefix -1.19 [-1.97, -0.50], share <= 0 = 1.0000; ceiling - full_all +2.06 [-0.01, +4.19], share <= 0 = 0.0265.
- **in-sample:** (a) full_clean - full_all -2.63 [-4.81, -0.50], share <= 0 = 0.9920; (c) full_clean - random at median tau -0.19 [-2.84, +2.47], share <= 0 = 0.5665; (b) full_clean above the random 95th percentile: False (share of draws >= full_clean 0.64). Verdicts: strict False, one-sided False.
  Secondary: vs random_matched -1.09 [-3.58, +1.51], share <= 0 = 0.8095; vs random_matched_k -1.18 [-3.57, +1.26], share <= 0 = 0.8275; full_all - prefix +1.97 [-0.16, +4.08], share <= 0 = 0.0340; full_clean - prefix -0.66 [-1.25, -0.17], share <= 0 = 0.9970; ceiling - full_all +0.18 [-1.09, +1.49], share <= 0 = 0.4065.
- In-sample, the other procedure: full_all 45.45 (tau 1.7744), full_clean 42.62 (tau 1.0158).

### PB: composition of the selected pairs (label-using)

cross-fitted (identical for both scores):

| arm | pairs | parent truly clean | k <= 1 | median k/n |
|---|---|---|---|---|
| full_clean | 748 | 100.0% | 19.9% | 0.500 |
| full_all | 2111 | 35.4% | 18.6% | 0.500 |
| random: median [5-95%] over draws | 748 | 36.0% [33.0%, 37.7%] | 18.4% [17.2%, 20.5%] | 0.500 [0.500, 0.500] |
| random_matched: median [5-95%] over draws | 748 | 39.0% [37.2%, 40.9%] | 20.3% [19.0%, 22.3%] | 0.500 [0.500, 0.500] |
| random_matched_k: median [5-95%] over draws | 748 | 38.6% [36.0%, 40.7%] | 21.1% [19.8%, 22.5%] | 0.500 [0.500, 0.500] |

in-sample (identical for both scores):

| arm | pairs | parent truly clean | k <= 1 | median k/n |
|---|---|---|---|---|
| full_clean | 748 | 100.0% | 19.9% | 0.500 |
| full_all | 2111 | 35.4% | 18.6% | 0.500 |
| random: median [5-95%] over draws | 748 | 36.0% [33.4%, 37.8%] | 18.5% [17.2%, 20.1%] | 0.500 [0.500, 0.500] |
| random_matched: median [5-95%] over draws | 748 | 38.4% [36.6%, 41.5%] | 20.1% [18.6%, 21.7%] | 0.500 [0.500, 0.500] |
| random_matched_k: median [5-95%] over draws | 748 | 37.7% [35.9%, 40.2%] | 20.6% [19.1%, 21.5%] | 0.500 [0.500, 0.500] |

Contamination: parent has a real error in 64.6% of 2111 pairs (V3 64.6%, V4 64.6%; by length quintile 0: 58.1%, 1: 58.2%, 2: 66.8%, 3: 77.2%, 4: 69.8%). Child pseudo label wrong (real first error before k): 37.8%; real first error at k 10.5%, after k 16.2%. Oracle pairs 748 (355 / 393 by fold).

### PB: distance to the label optimum and opened shares

- original: tau* 1.6989 (plateau 1.6982 - 1.6997). In-sample prefix_incumbent tau - tau* -0.2966, in plateau False, regret 0.64; full_all tau - tau* +0.1115, in plateau False, regret 1.17; full_clean tau - tau* -0.3636, in plateau False, regret 0.74. Cross-fitted regret prefix_incumbent -0.41, full_all 1.28, full_clean -0.19.
  - opened share, in-sample (all / clean answers / erroneous answers): prefix_incumbent 67.4% / 40.3% / 82.3%; full_all 58.9% / 30.5% / 74.5%; full_clean 68.8% / 42.0% / 83.6%; ceiling 61.8% / 33.0% / 77.6%.
  - opened share, cross-fitted (all / clean answers / erroneous answers): prefix_incumbent 66.6% / 39.0% / 81.7%; full_all 55.9% / 26.8% / 71.8%; full_clean 69.2% / 42.3% / 83.9%; ceiling 61.7% / 33.3% / 77.2%.
- corrected: tau* 1.5991 (plateau 1.5980 - 1.6003). In-sample prefix_incumbent tau - tau* -0.4943, in plateau False, regret 2.16; full_all tau - tau* +0.1989, in plateau False, regret 0.18; full_clean tau - tau* -0.5501, in plateau False, regret 2.81. Cross-fitted regret prefix_incumbent 0.71, full_all 2.06, full_clean 1.90.
  - opened share, in-sample (all / clean answers / erroneous answers): prefix_incumbent 74.7% / 47.5% / 89.6%; full_all 61.5% / 30.5% / 78.5%; full_clean 75.8% / 48.8% / 90.6%; ceiling 66.0% / 35.5% / 82.6%.
  - opened share, cross-fitted (all / clean answers / erroneous answers): prefix_incumbent 73.4% / 44.7% / 89.1%; full_all 58.4% / 27.7% / 75.3%; full_clean 75.0% / 48.0% / 89.8%; ceiling 68.2% / 38.3% / 84.6%.

### PB: Stage B2

- original: not run: the oracle did not pass the value criterion (cross-fitted)
- corrected: not run: the oracle did not pass the value criterion (cross-fitted)

## PRMB: 3499 dev answers (1751 / 1748 by fold), 354 question groups, 6907 full-answer pairs; metric PRMScore
Strata: length edges [7.0, 10.0, 13.0, 18.0] (10 strata); k edges [2.0, 4.0, 6.0, 10.0] (10 strata).

### PRMB, original score (single calibration)

| arm | cross-fitted PRMScore (primary) | opened | tau (fold 0 / fold 1) | in-sample PRMScore | opened | tau |
|---|---|---|---|---|---|---|
| full_all | 65.32 | 62.6% | 3.2889 / 2.9223 | 65.83 | 64.1% | 3.0275 |
| full_clean (oracle) | 66.85 | 69.7% | 2.6180 / 2.9343 | 67.58 | 73.0% | 2.5999 |
| random: median of draws [5-95%] | 65.44 [63.70, 67.50] | 63.1% | | 65.70 [62.48, 67.27] | 63.7% | |
| random at its median tau | 65.50 | 63.5% | 3.2126 / 2.9397 | 65.75 | 63.7% | 3.0551 |
| random_matched (length) at median tau | 65.40 | 62.8% | 3.1933 / 3.0195 | 65.72 | 63.6% | 3.0662 |
| random_matched_k (error step) at median tau | 65.65 | 63.4% | 3.1200 / 3.0441 | 65.76 | 63.7% | 3.0493 |
| prefix incumbent | 69.04 | 83.5% | 2.0383 / 1.8915 | 68.91 | 82.4% | 2.0353 |
| ceiling (label-optimal tau) | 69.14 | 85.7% | 1.8310 / 1.7586 | 69.21 | 85.5% | 1.8133 |

- **cross-fitted (primary):** (a) full_clean - full_all +1.53 [+1.20, +1.88], share <= 0 = 0.0000; (c) full_clean - random at median tau +1.35 [+1.06, +1.65], share <= 0 = 0.0000; (b) full_clean above the random 95th percentile: False (share of draws >= full_clean 0.12). Verdicts: strict False, one-sided False.
  Secondary: vs random_matched +1.45 [+1.15, +1.74], share <= 0 = 0.0000; vs random_matched_k +1.20 [+0.94, +1.48], share <= 0 = 0.0000; full_all - prefix -3.72 [-4.25, -3.17], share <= 0 = 1.0000; full_clean - prefix -2.19 [-2.62, -1.77], share <= 0 = 1.0000; ceiling - full_all +3.82 [+3.24, +4.39], share <= 0 = 0.0000.
- **in-sample:** (a) full_clean - full_all +1.75 [+1.44, +2.08], share <= 0 = 0.0000; (c) full_clean - random at median tau +1.83 [+1.49, +2.17], share <= 0 = 0.0000; (b) full_clean above the random 95th percentile: True (share of draws >= full_clean 0.04). Verdicts: strict True, one-sided True.
  Secondary: vs random_matched +1.87 [+1.53, +2.21], share <= 0 = 0.0000; vs random_matched_k +1.82 [+1.49, +2.16], share <= 0 = 0.0000; full_all - prefix -3.08 [-3.59, -2.62], share <= 0 = 1.0000; full_clean - prefix -1.33 [-1.67, -0.99], share <= 0 = 1.0000; ceiling - full_all +3.38 [+2.85, +3.96], share <= 0 = 0.0000.
- In-sample, the other procedure: full_all 65.75 (tau 3.0558), full_clean 67.48 (tau 2.6193).
- Convention b (sensitivity), cross-fitted: full_all 67.43 (tau 2.5682 / 2.7092, opened 72.2%), full_clean 67.50 (tau 2.6180 / 2.6119, opened 72.5%); full_clean - full_all +0.07 [-0.07, +0.21], share <= 0 = 0.1455.
- Convention b (sensitivity), in-sample: full_all 67.12 (tau 2.7222, opened 70.6%), full_clean 67.58 (tau 2.5999, opened 73.0%); full_clean - full_all +0.47 [+0.31, +0.63], share <= 0 = 0.0000.

### PRMB, corrected score (median of parent-bootstrap calibrations)

| arm | cross-fitted PRMScore (primary) | opened | tau (fold 0 / fold 1) | in-sample PRMScore | opened | tau |
|---|---|---|---|---|---|---|
| full_all | 65.97 | 65.8% | 3.0157 / 3.0469 | 65.88 | 65.4% | 3.0471 |
| full_clean (oracle) | 66.92 | 71.7% | 2.6467 / 2.8663 | 66.69 | 70.0% | 2.8338 |
| random: median of draws [5-95%] | 65.46 [63.93, 66.71] | 65.0% | | 65.79 [63.58, 67.17] | 65.2% | |
| random at its median tau | 65.60 | 64.6% | 3.1463 / 3.0575 | 65.80 | 65.1% | 3.0656 |
| random_matched (length) at median tau | 65.25 | 63.0% | 3.1363 / 3.1874 | 65.36 | 63.8% | 3.1358 |
| random_matched_k (error step) at median tau | 65.52 | 63.9% | 3.0458 / 3.1738 | 65.08 | 62.6% | 3.1787 |
| prefix incumbent | 68.94 | 86.1% | 1.7880 / 1.9962 | 69.09 | 86.7% | 1.8092 |
| ceiling (label-optimal tau) | 69.05 | 86.8% | 1.8007 / 1.8330 | 69.12 | 87.3% | 1.7906 |

- **cross-fitted (primary):** (a) full_clean - full_all +0.95 [+0.70, +1.25], share <= 0 = 0.0000; (c) full_clean - random at median tau +1.33 [+1.02, +1.66], share <= 0 = 0.0000; (b) full_clean above the random 95th percentile: True (share of draws >= full_clean 0.02). Verdicts: strict True, one-sided True.
  Secondary: vs random_matched +1.67 [+1.33, +2.02], share <= 0 = 0.0000; vs random_matched_k +1.40 [+1.10, +1.73], share <= 0 = 0.0000; full_all - prefix -2.97 [-3.55, -2.44], share <= 0 = 1.0000; full_clean - prefix -2.02 [-2.45, -1.61], share <= 0 = 1.0000; ceiling - full_all +3.08 [+2.53, +3.67], share <= 0 = 0.0000.
- **in-sample:** (a) full_clean - full_all +0.81 [+0.58, +1.05], share <= 0 = 0.0000; (c) full_clean - random at median tau +0.88 [+0.64, +1.13], share <= 0 = 0.0000; (b) full_clean above the random 95th percentile: False (share of draws >= full_clean 0.16). Verdicts: strict False, one-sided False.
  Secondary: vs random_matched +1.32 [+1.02, +1.63], share <= 0 = 0.0000; vs random_matched_k +1.61 [+1.27, +1.94], share <= 0 = 0.0000; full_all - prefix -3.21 [-3.81, -2.66], share <= 0 = 1.0000; full_clean - prefix -2.40 [-2.91, -1.92], share <= 0 = 1.0000; ceiling - full_all +3.24 [+2.68, +3.84], share <= 0 = 0.0000.
- In-sample, the other procedure: full_all 66.33 (tau 2.9302), full_clean 66.60 (tau 2.8524).
- Convention b (sensitivity), cross-fitted: full_all 66.82 (tau 2.9159 / 2.7038, opened 70.3%), full_clean 67.66 (tau 2.5772 / 2.5531, opened 75.0%); full_clean - full_all +0.84 [+0.58, +1.12], share <= 0 = 0.0000.
- Convention b (sensitivity), in-sample: full_all 66.66 (tau 2.8373, opened 70.0%), full_clean 68.23 (tau 2.3384, opened 79.0%); full_clean - full_all +1.57 [+1.25, +1.91], share <= 0 = 0.0000.

### PRMB: composition of the selected pairs (label-using)

cross-fitted (identical for both scores):

| arm | pairs | parent truly clean | k <= 1 | median k/n |
|---|---|---|---|---|
| full_clean | 928 | 100.0% | 9.3% | 0.500 |
| full_all | 6907 | 13.4% | 10.8% | 0.500 |
| random: median [5-95%] over draws | 928 | 13.3% [11.9%, 14.6%] | 10.9% [9.1%, 12.4%] | 0.500 [0.475, 0.532] |
| random_matched: median [5-95%] over draws | 928 | 13.3% [12.3%, 15.0%] | 10.4% [9.2%, 11.5%] | 0.500 [0.500, 0.508] |
| random_matched_k: median [5-95%] over draws | 928 | 13.4% [12.0%, 14.6%] | 9.7% [8.3%, 10.7%] | 0.500 [0.500, 0.545] |

in-sample (identical for both scores):

| arm | pairs | parent truly clean | k <= 1 | median k/n |
|---|---|---|---|---|
| full_clean | 928 | 100.0% | 9.3% | 0.500 |
| full_all | 6907 | 13.4% | 10.8% | 0.500 |
| random: median [5-95%] over draws | 928 | 13.5% [12.1%, 15.4%] | 11.0% [9.7%, 12.2%] | 0.500 [0.483, 0.521] |
| random_matched: median [5-95%] over draws | 928 | 13.8% [12.1%, 15.0%] | 10.6% [9.1%, 11.8%] | 0.500 [0.500, 0.506] |
| random_matched_k: median [5-95%] over draws | 928 | 13.9% [11.8%, 15.6%] | 9.7% [8.4%, 10.8%] | 0.500 [0.500, 0.544] |

Contamination: parent has a real error in 86.6% of 6907 pairs (V3 86.5%, V4 86.7%; by length quintile 0: 87.1%, 1: 88.7%, 2: 86.7%, 3: 86.3%, 4: 83.3%). Child pseudo label wrong (real first error before k): 38.3%; real first error at k 10.5%, after k 37.7%. Oracle pairs 928 (469 / 459 by fold).

### PRMB: distance to the label optimum and opened shares

- original: tau* 1.8133 (plateau 1.8131 - 1.8135). In-sample prefix_incumbent tau - tau* +0.2220, in plateau False, regret 0.31; full_all tau - tau* +1.2142, in plateau False, regret 3.38; full_clean tau - tau* +0.7867, in plateau False, regret 1.63. Cross-fitted regret prefix_incumbent 0.11, full_all 3.82, full_clean 2.29.
  - opened share, in-sample (all / clean answers / erroneous answers): prefix_incumbent 82.4% / 53.1% / 87.0%; full_all 64.1% / 29.0% / 69.6%; full_clean 73.0% / 39.5% / 78.2%; ceiling 85.5% / 59.6% / 89.6%.
  - opened share, cross-fitted (all / clean answers / erroneous answers): prefix_incumbent 83.5% / 55.2% / 87.9%; full_all 62.6% / 28.5% / 68.0%; full_clean 69.7% / 34.9% / 75.1%; ceiling 85.7% / 60.7% / 89.7%.
- corrected: tau* 1.7906 (plateau 1.7905 - 1.7906). In-sample prefix_incumbent tau - tau* +0.0186, in plateau False, regret 0.03; full_all tau - tau* +1.2566, in plateau False, regret 3.24; full_clean tau - tau* +1.0432, in plateau False, regret 2.43. Cross-fitted regret prefix_incumbent 0.11, full_all 3.08, full_clean 2.13.
  - opened share, in-sample (all / clean answers / erroneous answers): prefix_incumbent 86.7% / 63.8% / 90.3%; full_all 65.4% / 30.2% / 71.0%; full_clean 70.0% / 36.4% / 75.3%; ceiling 87.3% / 65.1% / 90.7%.
  - opened share, cross-fitted (all / clean answers / erroneous answers): prefix_incumbent 86.1% / 61.9% / 89.9%; full_all 65.8% / 30.4% / 71.3%; full_clean 71.7% / 38.3% / 76.9%; ceiling 86.8% / 64.1% / 90.4%.

### PRMB: Stage B2

- original: not run: the oracle did not pass the value criterion (cross-fitted)
- corrected (first feasibility look, not a candidate): in-sample 2374 pairs, truly clean 27.3%, tau1 3.0471, tau2 3.0466, PRMScore 65.88, opened 65.4%; cross-fitted fold 0: 1103 pairs, truly clean 28.4%, tau1 3.0157, tau2 2.9451, fold 1: 1245 pairs, truly clean 26.3%, tau1 3.0469, tau2 3.0438; PRMScore 66.14, opened 66.7%.
