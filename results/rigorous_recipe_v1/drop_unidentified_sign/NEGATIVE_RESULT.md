# Negative result: dropping members with an unidentified sign (C4.U-D, Step 515)

**Hypothesis.** The frozen C4.U collapses in 18% of refit draws on Socratic Qwen-7B because one member
(energy_innovation) has a coin-flip C4 sign. Dropping members whose sign is not identified from the data would remove
the collapse without costing PRMScore elsewhere.

**Arms.**
- C4.U: frozen.
- C4.U-D v1: drop when the 95% answer-bootstrap interval of corr(x_j, s) contains 0, with s fixed.
- C4.U-D v2: drop when the sign agrees in fewer than 95% of 50 answer-bootstrap resamples, with s refit on each.

Both use 1,000 source-grouped refit draws (the Step-513 machinery). The protocol and decision rule were committed
before any result.

**Win/loss.** Loses.
- Pre-declared rule 2 fails in both versions. Collapse share on Socratic Qwen-7B goes 18% → 27% (v1) and 18% → 88% (v2).
- No PRMScore gain in any cell.
- v2's three drops all cost points: −0.26 (PRMBench Qwen-72B), −0.56 (PRMBench RLHFlow) and −6.37 (Socratic Qwen-7B).
- Rule 1 ("no significant loss") passes only because draws without a drop are identical to C4.U.

**Effect with CI.** Socratic Qwen-7B, v2 − C4.U: −6.37 [−7.12, 0.00]. Worse in 91% of draws, better in none.

**Three reasons.**
1. The members whose sign is unstable are informative, not noise. Oriented by their full-data C4 sign, their labelled
   within-AUC is .605–.636. A correlation near 0 with s means the member is complementary to the score, not useless.
2. The instability comes from refitting s, not from sampling the answers. With s fixed, the sign is stable (agreement
   .85–1.00), so the s-fixed test (v1) drops almost nothing on the full data.
3. Removing the member makes the "wrong sign" state permanent. The collapse in C4.U is the state in which the member's
   contribution is lost or reversed.

**Direction vs implementation.** The direction "remove the member" is closed: the right move is to keep it. The
underlying problem stays open: C4 orients each member by its correlation with a score built from the same columns,
and that cannot identify the sign of a complementary member. A different orientation source would be a new candidate
with a new recipe id. The cross-group block (XB) already lost to C4 in Step 512.
