# Stage A notes (2026-12-02): parity gates, findings and open design questions

These notes sit outside PROTOCOL.md so that its hash, recorded in GATES.json, stays valid. They are dev only. The only
labelled numbers here belong to arms that already existed (gates 5 and 7).

## Gate results (GATES.json)

GATES.json holds the full log. Every gate passed.

1. **SynCal tau on prefix pairs.** Reproduced exactly: 1.4023637527655426 / 2.035306788637433.
2. **Corrected recalibrated tau.** Reproduced exactly: 1.1048307857604516 / 1.8091975308112014. Both the archived path
   and the vectorized prefix calibrator give it.
3. **Real side.**
   - The table equals TABLES.json, of which only the dev key is read; the file also holds test-side telemetry tables.
   - GAP, the original score and the corrected score recomputed through `Heads` equal the frozen dev arrays (max
     |diff| 0 / 2.7e-15).
   - The frozen flag sets are reproduced.
4. **Pairs.** 2,111 / 6,907 pairs, in the archived order. Every child has its parent's step count.
5. **Step 530 full design.** Reproduced exactly through its own path (A.prefixes with prefix = whole answer):
   - beta .49 / .45 and tau 1.8114 / 3.0275;
   - pseudo maximum 26.013 / 53.779;
   - zero-flag shares .4106 / .359 and keep shares .4951 / .4488;
   - real dev metric 43.108 / 65.831.
   SynCal's dev metric gives 43.6362 / 68.9099.
6. **FullCal.** The vectorized full-answer calibrator equals the reference on every checked case: all pairs, 5 subsets
   and 5 parent-bootstrap multiplicities, for both scores and both PRMB conventions. Its bootstrap median equals
   `G.recalibrated_tau` on the full layout.
7. **Contamination.** The parent wrong share is 64.57% (PB) and 86.56% (PRMB).

## Why the primary path's tau differs slightly from Step 530's

The primary path uses the real dev arrays as the pseudo-clean side. It gives tau 1.81046 (PB) and 3.02746 (PRMB),
against 1.81137 and 3.02750 through Step 530's builder. The beta is the same in both.

The cause:
- Step 530's builder re-z-scores realized_z over each prefix. With the prefix equal to the full answer, the column
  changes by at most 1.1e-7 (`logs/HIST_DIFF.json`).
- RankGauss maps a value through its mid-rank in the dev reference. A real dev value is an exact member of that
  reference, and members can share large tie blocks (up to 770 equal values in column 11). A perturbation of 1e-7
  moves the value off its tie block.
- On PB the result is a score change in 98.7% of the clean rows: median 2.4e-5, more than 1e-3 in 12.3%, and at most
  0.058.
- On PRMB the change reaches 99.8% of the clean rows: median 8.6e-6, more than 1e-3 in 6.8%, and at most 0.045. Tie
  blocks there reach 1,158 values.
- GAP flags are unchanged, because head 1 is a per-answer z.

So Step 530's pseudo-clean side was only approximately the real pool. The primary path is exact.

The primary path's real metric is not computed in Stage A, because its tau is not identical to Step 530's.

## Label-free numbers of `full_all` (in-sample, GATES.json `label_free_full_all`)

| bench | score | prefix incumbent: tau, opened share | full_all: tau, opened share |
| --- | --- | --- | --- |
| PB | original (single) | 1.4024, 67.4% | 1.8105, 58.9% |
| PB | corrected (bootstrap median) | 1.1048, 74.7% | 1.7980, 61.5% |
| PRMB | original (single), convention a | 2.0353, 82.4% | 3.0275, 64.1% |
| PRMB | original (single), convention b | | 2.7222, 70.6% |
| PRMB | corrected (bootstrap median), convention a | 1.8092, 86.7% | 3.0471, 65.5% |
| PRMB | corrected (bootstrap median), convention b | | 2.8373, 70.0% |

**PB.** The full design removes most of the corrected score's over-opening. The opened share counts answers and needs
no label. Whether that helps F1 is a Stage B question.

**PRMB.** The full-answer tau sits far above SynCal's (3.03 against 2.04). Step 530's label-using optimum for the
original score was 1.81, which opens 85.5% of answers, an existing number. So the full design opens too few PRMB
answers; convention b raises the opened share a little.

Contaminated hosts carry high-scoring flagged steps at their real errors. In this design, they plausibly push tau up,
away from the optimum, which is the opposite of the prefix case. Whether this is so is exactly what the oracle arm
measures.

## Known data property

Before k, a child's telemetry equals its parent's in every V3 child. The exceptions are 1 of 3,489 PRMB V3 children,
13 of 421 PB V4 children and 342 of 3,418 PRMB V4 children. In those, the difference spans all channels, at up to 15
steps before k (`logs/PROBE.json`). The prefix design shares this property; it is not corrected.

## Design questions for the orchestrator (before Stage B)

1. **PRMB pseudo-metric.**
   - Convention a is the primary one. It continues Step 530: every child step except k counts as valid, so a flag on
     a post-k child step counts as a false alarm. This may push the full-answer tau up: Step 530's PRMB full tau was
     3.03, against a real optimum of 1.81.
   - Convention b leaves the post-k child steps unscored. It is declared as a sensitivity.
   - Should b be primary instead?
2. **Cross-fit as the primary mode.** In the full design, the in-sample oracle calibrates on the very clean answers it
   is then scored on.
3. **Matched-random strata.** They use family x subset x answer-length quintile, without k.
4. **Procedures.** The original score uses a single calibration; the corrected score uses the 200-draw
   parent-bootstrap median.
