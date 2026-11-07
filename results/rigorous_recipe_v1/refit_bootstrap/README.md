# Refit bootstrap: C10, C10.Us, C4.Us, C4.U (Step 513, 2026-11-07)

Written BEFORE the run. The decision rule below is fixed before any result is seen.

## Question

Every CI in Steps 495-512 holds the fit fixed: the partition, member signs, group weights, cross-group fit and
count are computed once on the full cell, and only the answers that score them are resampled. Six reviews flagged
that these CIs are too narrow. Before choosing between C4.Us and C10 (consultant's recommendation, Step 512; Omri
answered "Yes, refit bootstrap" on 2026-11-07), this run asks: **do the differences between the candidates survive
the noise of refitting the whole pipeline?**

## Design

- **Draws:** rows 1..B of `E.boot_weights(c)`, the same source-grouped answer draws as every earlier fixed-fit CI
  (Socratic grouped by source; PRMBench grouped by `c.groups`). Row 0 is the full sample.
- **Per draw:** materialize the resampled cell (each drawn answer repeated as often as its group was drawn), then
  refit EVERYTHING on it: L-SML partition and score s, GAP votes, C4 signs, C10 rank-one flips, Parisi |u| weights,
  the Jaffe-2015 cross-group fit, posterior, count round(sum P) (min 0) and top-k. AUTO (L-SML on [z(PRM), N16]) and
  TELE16 (L-SML on N16; matches the stored TELE_N16 arm to 1.7e-7) are refit the same way, with GAP flags.
- **Scoring:** in-sample on the draw (the method is transductive: it fits on the answers it scores). Copies of one
  answer get identical flags and ranks (asserted), so the draw's PRMScore and within-AUC are the count-weighted
  versions over the original answers, exactly the formula `S8.boot` uses.
- **Not refit:** the global affine standardization of column 1 (raw PRM probability). Downstream, the columns are
  re-standardized (Xo) and the PRM vote of column 1 is absolute (p > .5), so this has no effect beyond the L-SML
  fit's sensitivity to one column's global scale near 1.
- **Arms:** C10 (= C10.EQ, current carry), C10.Us, C10.U, C4.EQ (= C4_0), C4.Us, C4.U, AUTO+GAP, TELE16+GAP.
- **Parity (asserted):** on row 0 every C-arm's rank and flags equal `review_after_stage4/lit_within/run.py:method`
  bit for bit, and their PRMScore equals `lit_within/RESULTS.json`; AUTO+GAP and TELE16+GAP PRMScore equal
  `review_after_stage4/papers_cmp/out/RESULTS.json`.
- **Reported per contrast:** the full-data difference, the fixed-fit 95% CI on the SAME B draws, the refit 95%
  percentile CI, the refit bootstrap mean, and the width ratio refit/fixed.
- **Label-free stability diagnostics per draw:** number of groups K, adjusted Rand index of the partition against
  the full-data partition, C4 signs, C10 flipped columns, prevalence per arm.

## Contrasts

- **Primary:** C4.Us - C10 (PRMScore, official), 8 cells.
- **Secondary:** C4.Us - C4.EQ, C4.U - C4.Us, C10.Us - C10, C4.EQ - C10, C4.U - C10, and each of C10 / C4.Us / C4.U
  minus AUTO+GAP and minus TELE16+GAP. Within-AUC beside PRMScore. No multiplicity correction (declared).

## Decision rule (fixed before the run)

"Significant loss" = the refit 95% CI of the difference lies entirely below 0.

1. **Primary.** Adopt C4.Us as the new carry if C4.Us - C10 has a significant loss in **at most one PRMBench cell
   and at most one Socratic cell**. Reason: C10's orientation step is refuted by a labelled check (Step 512), C4.Us
   has no refuted step and takes its within-group weights from a published estimator (Parisi 2014), and Omri prefers
   a literature algorithm unless performance drops significantly.
   Otherwise C10's advantage survives refit noise in two or more cells of a benchmark. Then nothing is adopted
   automatically: the result goes to Omri, because C10's gain then needs an explanation that its refuted premise does
   not give.
2. **Vote weighting.** C4.U replaces C4.Us only if C4.U - C4.Us has no significant loss in any cell.
3. **Historical.** Report whether the adopted arm stays above AUTO+GAP and TELE16+GAP under refit. No choice
   depends on this.

Labels are used only to score. No arm, parameter or threshold is chosen from these results beyond the rule above.
