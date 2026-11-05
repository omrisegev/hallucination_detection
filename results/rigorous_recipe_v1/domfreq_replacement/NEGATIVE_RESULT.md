# Negative result: continuous "change" channels in place of, or beside, dominant_freq16 in C10

**Hypothesis (one sentence):** dominant_freq16 is near-binary inside answers. Replacing it, or supplementing it, with a continuous change channel (JS_flat16, JS_sent32 or SUR_sent8) would raise C10's PRMScore, reduce Socratic's dependence on column 11, and let the earlier threshold-based vote rules (C12 and the threshold study) work.
**Date / step:** 2026-11-05, Step 506
**Benchmark / population:** the same evaluation rows as C10 (`orientation_c10`).
- **PRMBench:** 4 PRMs × R1, plus R0 as a bridge. 6,969 answers per cell; true step error rate .158.
- **Socratic:** 4 PRMs × R0; true rate .343.
- **Bootstrap:** paired, `E.boot_weights`, 2000 draws; Socratic grouped by source problem.
- **Inputs:** `inputs_three_v2`. All 8 sha256 match the export MANIFEST.
- **Empty steps:** 15/105/15/105 zero-token PRMBench steps, filled with the answer mean as the bank does.

## Arms compared

PRMScore difference from C10. Order: Qwen-7B / Qwen-72B / PURE / RLHFlow. Source: `RESULTS.json`. ProcessBench is out of scope, so Socratic takes its column.

| arm | what it is | PRMBench R1 | Socratic R0 |
|---|---|---|---|
| reference: C10, min k = 0 | adopted carry | 71.47, 73.06, 69.93, 67.20 | 72.69, 60.14, 67.38, 55.87 |
| bridge: DROP | column 11 removed | −0.03, 0.00, +0.05, +0.37 | −4.89, −0.52, −0.90, −2.42 |
| REP JS_flat16 | column 11 replaced | −0.17, −0.03, +0.15, +0.32 | −1.17, +0.80, −0.58, −2.93 |
| REP JS_sent32 | column 11 replaced | −0.28, −0.13, −0.09, +0.37 | −0.99, +1.23, −0.25, −23.83 |
| REP SUR_sent8 | column 11 replaced | −0.26, +0.05, +0.11, +0.28 | −3.84, 0.00, −0.57, −6.09 |
| ADD JS_flat16 | 19th column | −0.03, −0.36, −0.23, +0.04 | −0.14, +0.36, −0.95, +0.71 |
| ADD JS_sent32 | 19th column | 0.00, 0.00, −0.12, +0.10 | −0.15, +1.08, −0.72, −2.64 |
| ADD SUR_sent8 | 19th column | −0.03, −0.61, +0.07, +0.05 | −5.16, +3.04, +0.20, −2.79 |

**Win/loss, REP against C10, counting only cells whose paired CI excludes 0:**

| | wins | losses |
|---|---|---|
| PRMBench R1 | 4 | 2 |
| Socratic | 2 | 8 |

**Where the PRMBench gains sit:**
- All 4 wins have |Δ| ≤ 0.37, and 3 of them are on RLHFlow.
- On RLHFlow, REP minus DROP is −0.09 to −0.01, so the gain comes from removing dominant_freq16, not from the new column.

**Threshold attempts with column 11 replaced:**
- **C12:** the pre-declared flat-region rule now picks a threshold in 7 of 36 curves, all RLHFlow, against 1 of 20 before. Those picks lose to C10 by −2.17 to −5.61.
- **Threshold study:** the best rule averages −1.90 to −2.00 below C10, against −1.91 with dominant_freq16. It beats C10 in 0 of 8 cells.

Source: `THRESHOLDS_SUMMARY.json`.

## Three plausible reasons it failed

1. **The fragility comes from C10's per-cell partition and orientation, not from the column's lack of continuity.**
   - **The columns differ sharply in ties:** dominant_freq16 has 64–87% of steps tied inside their answer; the new columns have ≤ 3% (`TIES.json`).
   - **Removal hurts them about as much:** removing a new column from REP moves Socratic by up to 3.90, and by 21.41 for JS_sent32 RLHFlow, compared with 4.89 for dominant_freq16 (`02_fragility.png`).
   - **No new group forms:** the new column joins the change group, a singleton, the level group or the PRM pair, depending on the cell.
2. **The spectral cross fit has no guard against label switching.**
   - In Socratic RLHFlow with JS_sent32, the estimated prevalence jumps to .888 and the group weight is −0.62. The latent "error" class becomes the majority, giving PRMScore 32.04.
   - One column swap triggers this, so the defect is in C10's cross layer, not in the feature.
3. **The new channels' signs are not stable across cells.**
   - With the sign fixed by C10's orientation, each feature ends with the opposite final sign in 1–2 of 8 cells as REP, and in 2–4 of 8 as ADD.
   - A channel whose risk direction is not identified label-free cannot form a reliable vote.

## Verdict
- [ ] closes the DIRECTION (the idea cannot work under this access/contract)
- [x] closes this IMPLEMENTATION only (roster, lambda, readout, bank); the idea stays open

This test closes the three exported features as replacements or additions inside C10. It does not close the search for a channel that forms a new, stable, conditionally independent group, and none of the three did.

## What would reopen it

A candidate that passes three label-free checks before PRMScore is examined:
1. few within-answer ties;
2. the same final sign in all 8 cells;
3. the same new singleton group in all 8 cells.

Separately, a label-switch guard in C10's cross fit should come first: anchoring the latent class to the PRM group's direction, or rejecting a prevalence above .5. That would remove the −23.83 collapse independently of any feature.

**Source files:** `run.py` and `run_thresholds.py` (Part B/C; it reuses `threshold_study/B_labelfree/run.py`, which gained a backward-compatible X_override), `RESULTS.json`, `THRESHOLDS_SUMMARY.json`, `TIES.json`, `ALIGN.json`, `run.log`, `logs_thresholds/`, `01_vs_c10.png`, `02_fragility.png`, `03_c12_curves.png`.

The results come from `python run.py`, then `python run_thresholds.py <feature>` for each feature. Checked: 12/12 cell-representations in Part A, 24/24 feature-cells in Part B/C. C10 parity was asserted 12/12, and GAP and C10-rank parity 24/24.
