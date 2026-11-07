# Dropping members whose sign cannot be identified: C4.U-D vs the frozen C4.U (Step 515, 2026-11-07)

Written BEFORE the run. The arm, the test and the decision rule below are fixed before any result is seen.

## Question

Step 513 found that the frozen recipe C4U-parisi-within-jaffe-cross-v1 collapses (more than 2 points below its
full-data PRMScore) in 18% of refit draws on Socratic Qwen-7B. The trigger is the C4 sign of energy_innovation:
its correlation with the L-SML score s is near 0, so its sign is a coin flip across draws, and so are the member's
contribution to its group score and to its group vote. Omri asked (2026-11-07) to run the proposed fix even though
C4.U is already frozen: **does removing members whose C4 sign is not identified from the data remove the collapse,
without costing PRMScore elsewhere?**

## Arm

**C4.U-D = C4.U (`frozen_c4u/c4u.py`) with exactly one change**, inserted between recipe steps 4 and 5:

- **Sign-identifiability test** for every column j >= 1 that L-SML assigned to a group (column 0, the anchor, is never
  oriented and never tested; column 1, the raw PRM probability, is tested like every other column; no column is
  protected). With s, the partition and the votes held fixed, draw `B_in = 500` answer-level bootstrap resamples of
  the cell (each answer kept whole, multinomial counts, fixed seed 0) and compute corr(x_j, s) on each.
- **Drop rule:** if the 95% percentile interval of these 500 correlations contains 0, the column is removed from its
  group: from the group score and from the group vote.
- **Everything else as in C4.U**, on the remaining members: Parisi |u| weights for groups that still have >= 3
  members, equal weights for pairs and singletons; a group with no members left disappears; the cross-group fit,
  posterior, ranking, count round(sum P) with min 0, and top-k are unchanged in form.
- **Failure:** if fewer than 3 groups remain or the group holding column 0 is gone, the arm fails. In the bootstrap a
  failed draw is scored with C4.U's flags for that draw and counted; more than 1% failed draws in any cell makes the
  arm not adoptable.

Unit of the inner bootstrap: the answer. The recipe sees one cell and no source-problem ids, so the test does not use
them. The outer bootstrap (below) is source-grouped as before.

## Evaluation

- **Draws:** the same 1,000 source-grouped refit draws as Step 513 (`E.boot_weights(c)` rows 1..1000; row 0 = full
  sample), whole pipeline refit on each draw, scored in-sample (`refit_bootstrap/run.py` machinery).
- **Arms computed here:** C4.U and C4.U-D, sharing one L-SML fit and one vote matrix per draw.
- **Parity (asserted):** on row 0, C4.U's rank and flags equal `frozen_c4u/c4u.py` bit for bit; on every row, C4.U's
  PRMScore and within-AUC equal the stored Step-513 values (`refit_bootstrap/cells/*.npz`) to 1e-9. AUTO+GAP and
  TELE16+GAP per-draw values are reused from those files (same draws).
- **Reported:** C4.U-D − C4.U (primary), C4.U-D − AUTO+GAP, C4.U-D − TELE16+GAP: full-data difference and refit
  95% percentile CI, PRMScore and within-AUC; collapse share; dropped columns on the full data and drop frequency
  per column over draws; number of groups; failures.
- **Collapse share (common threshold):** share of draws whose PRMScore is below C4.U's full-data PRMScore minus 2,
  for both arms.
- **Labelled diagnostic (not used for any choice):** within-AUC of each dropped column, oriented by its full-data
  C4 sign.

## Decision rule (fixed before the run)

"Significant loss" = the refit 95% CI of C4.U-D − C4.U lies entirely below 0 (PRMScore, official).

C4.U-D is put to Omri as a successor recipe (new id; the frozen C4.U is not edited) only if all three hold:

1. no significant loss in any of the 8 cells;
2. collapse share on Socratic Qwen-7B lower than C4.U's;
3. failures in at most 1% of draws in every cell.

Otherwise C4.U stays the frozen recipe unchanged and the result is recorded as a negative result. No threshold,
B_in or arm is changed after the run. No multiplicity correction (declared).

## Amendment before any result: version 2 of the test (written while version 1 runs, before its output)

**Why.** A label-free check on the full data, done after committing version 1 and before any score was seen, showed
that version 1 cannot catch the instability it targets. With s held fixed, even r = −0.031 (energy_innovation,
Socratic Qwen-7B, 26,052 steps) has an answer-bootstrap interval of [−0.045, −0.018], so nothing is dropped there.
The instability in Step 513 comes from refitting s, not from the sampling of answers:

| cell, column | r on full data | sign agreement, s fixed, source-grouped draws | sign agreement, s refit (Step 513) |
|---|---|---|---|
| Socratic Qwen-7B, energy_innovation | −0.031 | 1.000 | 0.575 |
| PRMBench Qwen-72B, top50_js | −0.010 | 0.853 | 0.710 |
| PRMBench RLHFlow, energy_innovation | −0.018 | 0.978 | 0.805 |

Answer-level resampling WITH s refit (50 draws, full data) flags exactly these three columns (agreement .72, .88,
.94) and no other column in these cells. Version 1 still runs and is reported as declared.

**Arm C4.U-D2.** As C4.U-D, with one different test: on `B_in = 50` answer-level bootstrap resamples of the cell
(multinomial counts, fixed seed 0), refit L-SML (partition and s) and compute corr(x_j, s_b). Agreement = share of
resamples whose sign equals the sign of corr(x_j, s) on the cell itself. **Drop if agreement < 0.95** (that is, at
most 47 of 50). Same tested columns (j >= 1, assigned to a group), same removal, failure handling, evaluation draws,
parity checks, reported quantities and **the same three-part decision rule**, applied to C4.U-D2 − C4.U.

Code: `run_refit.py` (imports `run.py` unchanged and replaces only the test). Outputs: `cells_refit/`,
`RESULTS_refit.json`, `run_refit.log`.
