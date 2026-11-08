# Negative result: C4.U on telemetry only does not consistently beat TELE16 (C4U-T16, PRMBench R1)

**Hypothesis.** Running every C4.U stage on the 16 telemetry channels alone gives a gain over TELE16 (L-SML on the
same 16 channels, GAP flags) in the same way the full C4.U, with the PRM columns, beats TELE16 in 4/4 PRMBench cells
(Omri, 2026-11-08; representation R1).

**Arms.** One change at a time.
- TELE16: stored N16 channels (R0), L-SML, GAP.
- TELE16-R1: R1 channels, L-SML, GAP.
- C4U-T16: R1 channels, all C4.U stages. The PRM-dependent steps are replaced as listed in PROTOCOL.md: s oriented by
  the channel mean, no exempt or absolute column, cross-group sign by the "most groups better than random" rule.
- C4U-T16 rank + GAP: a decomposition readout.
- Context: frozen C4.U and AUTO+GAP.

The protocol and code were committed (b8b88ddf) before the full run. There are 1,000 refit draws per cell, the same
source-grouped draws as Step 513.

**Win/loss.** No consistent gain. Primary contrast C4U-T16 − TELE16, PRMScore, refit 95% CI:
- one significant gain: RLHFlow;
- one significant loss: PURE;
- two inconclusive cells: Qwen-7B and Qwen-72B.

**Effect with CI.** C4U-T16 − TELE16 (PRMScore):

| cell | difference [refit 95% CI] |
|---|---|
| Qwen-7B | −0.02 [−0.84, +0.41] |
| Qwen-72B | −0.95 [−2.00, +0.34] |
| PURE | −0.76 [−1.19, −0.34] |
| RLHFlow | +1.15 [+0.54, +1.73] |

Within-AUC: −.007 / −.001 / −.005 / +.013, with significant losses in Qwen-7B and PURE and a significant gain in
RLHFlow.

**Three reasons.**
1. **The R1 representation hurts telemetry alone.** TELE16-R1 − TELE16 = −0.01 / −1.36 / −0.97 / −0.80, the last three
   significant. R1 was chosen in stage 1 with the PRM columns present; it does not transfer to the telemetry-only
   bank.
2. **The count is miscalibrated without the PRM.** Estimated prevalence is .190 / .270 / .172 / .117 against a true
   .158 (labelled diagnostic).
   - On Qwen-72B the count costs 1.01 points against GAP on the same ranking (68.73 vs 69.74), at 1.40 flags per true
     error.
   - Qwen-72B's partition is also unstable under refit: K = 4 in 64% of draws and K = 7 in 25%.
3. **Most of C4.U's advantage over TELE16 comes from the PRM columns.** C4U-T16 − C4.U = −2.19 / −3.85 / −1.99
   (significant) / −0.56 (inconclusive). The only cell where telemetry alone keeps a gain is RLHFlow, whose PRM is the
   weakest (PRM-alone within-AUC .662).

**Direction vs implementation.** The direction is not closed. On the same R1 inputs, C4.U's ranking beats L-SML in
3/4 cells under the GAP count:
- Qwen-72B: +1.41 [+0.05, +1.99];
- PURE: +0.41 [+0.10, +0.77];
- RLHFlow: +1.36 [+0.92, +1.88].

What fails is the combination with R1 and, on Qwen-72B, the count. Not tested, each needs Omri's decision:
- the same stages on R0 (Omri asked for R1);
- the standalone base-model telemetry, which is a different input from TELE16;
- Socratic, where R1 needs a download.
