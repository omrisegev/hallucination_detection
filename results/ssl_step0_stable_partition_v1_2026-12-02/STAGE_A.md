# Stage A record: protocol, infrastructure and parity (dev only, 2026-12-02)

**What happened.**
- `PROTOCOL.md` and `lib.py` are written, and every parity gate passes.
- No labelled number (F1, PRMScore, hits) was computed for any new arm.
- Dev labels were loaded once, only to score the two existing reference rows: frozen SynCal (R1) and the Step 534
  recipe (R2).
- The test side was never opened.

## Parity gates (`stageA_parity.py` -> `stageA_parity.json`, all PASS)

| gate | PB | PRMB |
| --- | --- | --- |
| RankGauss input = archived head-2 input; head 1 and GAP flags reproduced | exact | exact |
| free-rule head 2 reproduces SynCal's weights, partition and flags | max error 0 | max error 0 |
| residuals with fixed groups | 25.88077 (SynCal's 6 groups), 25.88464 (4 groups) | 17.75893 |
| R1, frozen SynCal F1 / PRMScore | 43.636 | 68.910 |
| R1 at the matched count (midpoint threshold) | 43.636 (flags differ slightly: tau 1.40057 vs 1.40236) | 68.910 (same flags) |
| R2, Step 534 recipe: sealed FROZEN hash; flags recomputed from its frozen score | 45.874; opened 1,143, exact 371, clean 375 | 68.661 |
| R2 vs R1 (2,000 draws, seed 20261118) | +2.24 [+0.61, +3.87] | -0.25 [-0.43, -0.08] |
| pseudo-benchmark: archived pseudo GAP flags and scores; `A.calibrate` reproduces tau | 1.40236 exact (2,111 pairs) | 2.03531 exact (6,907 pairs) |
| `lib.group_bootstrap` = Step 535's helper; reproduces its first refit partitions | 5 of 5 | 3 of 3 |
| self-tests: random partitions, trio noise, folds, shifts, ARI | pass | pass |

## Feature-only design quantities (`stageA_design.json`, `stageA_step0_rules.json`; no label read)

- **Consensus partitions.** B = 200 resamples, with seeds 20261204 (PB) and 20261205 (PRMB).
  - PB: the four-group split 0,1,3,4,5 | 2,11,12 | 6,7,8,9,10 | 13,14,15. It matches 75.5% of resamples, with a
    nearest co-assignment to 0.5 of 0.755.
  - PRMB: SynCal's own partition, matching 93% of resamples, with a margin of 0.46.
- **Step-0 sizes.** The open questions are in `PROTOCOL.md`, "Open design questions".
- **Run time.**
  - Consensus: 10 s on PB, 31 s on PRMB.
  - Nested stability endpoint (200 x 50), estimated: about 8 min on PB and 24 min on PRMB.

## Files

| file | content |
| --- | --- |
| `PROTOCOL.md` | the pre-declared protocol; its open design questions are to be settled before the freeze |
| `lib.py` | feature-only loader, a label loader that records each call, consensus, fits, step-0 terms, placebos, folds, scoring |
| `stageA_parity.py`, `.json`, `.log` | the parity gates |
| `stageA_design.py`, `.json`, `.log` | consensus partitions, step-0 deltas and timing (feature-only) |
| `stageA_step0_rules.py`, `.json`, `.log` | five label-free step-0 size rules (feature-only) |
