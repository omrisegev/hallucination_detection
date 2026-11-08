# Negative result: C4.U on telemetry only does not consistently beat TELE16 on R0 either (C4U-T16-R0, PRMBench)

**Hypothesis.** Step 516 found that in 3/4 cells the R1 representation alone hurt TELE16. Running every C4.U stage on
TELE16's own R0 channels would therefore give a consistent gain over TELE16 (Omri, 2026-11-08, follow-up to Step 516).

**Arms.** One change at a time on R0, on the same L-SML fit as TELE16:
- TELE16: L-SML, GAP.
- C4U-T16-R0 rank + GAP: the C4.U ranking with GAP's count; a decomposition readout.
- C4U-T16-R0: every C4.U stage, with Step 516's PRM replacements unchanged.

Paired context on the same draws, from Step 516's stored arrays: C4U-T16 (R1), the frozen C4.U and AUTO+GAP. The same
draws are asserted on all 1,001 refit rows and all 2,001 fixed rows. The protocol and code were committed (bc1a8736)
before the full run.

**Win/loss.** No consistent gain. Primary contrast C4U-T16-R0 − TELE16, PRMScore, refit 95% CI:
- one significant loss: PURE;
- three inconclusive cells.

**Effect with CI.** C4U-T16-R0 − TELE16 (PRMScore):

| cell | difference [refit 95% CI] |
|---|---|
| Qwen-7B | −0.17 [−0.70, +0.83] |
| Qwen-72B | +0.33 [−0.31, +0.96] |
| PURE | −1.18 [−1.65, −0.53] |
| RLHFlow | +0.72 [−0.15, +1.51] |

Within-AUC: −.0006 inconclusive / +.0038 gain / −.0039 loss / +.0051 gain.

**Three reasons.**
1. **The count, not the ranking, removes the gain.** Without the PRM, the posterior count is miscalibrated (labelled
   diagnostic):
   - estimated prevalence .216 / .202 / .190 / .106 against a true .158;
   - flags per true error 1.38 / 1.29 / 1.22 / 0.69, against 1.02–1.15 for TELE16;
   - 5.0% of RLHFlow answers get no flag.

   Against GAP on the same ranking, the count costs −0.77 / −0.24 / −1.27 (significant) / −0.21.
2. **On PURE the C4.U ranking adds nothing.** Rank + GAP − TELE16 = +0.09 [−0.29, +0.35], and the within-AUC drops by
   .004. With the count's −1.27, that gives the one significant loss.
3. **The PRM columns still carry most of C4.U's advantage.** C4U-T16-R0 − C4.U = −2.35 / −2.57 / −2.41 (significant) /
   −0.99 (inconclusive). Switching R1 to R0 inside the C4.U stages is mixed: +1.28 [+0.03, +2.45] on Qwen-72B, and
   −0.16 / −0.42 / −0.43 (inconclusive) on the others.

**Direction vs implementation.** The direction is not closed. On R0, the C4.U ranking under GAP's count beats TELE16
in 3/4 cells:
- Qwen-7B: +0.59 [+0.02, +0.92];
- Qwen-72B: +0.57 [+0.10, +1.04];
- RLHFlow: +0.93 [+0.38, +1.31].

This matches Step 516 on R1. The failing component is the posterior count without a PRM to calibrate it. That
readout was a decomposition, not a candidate. Testing it as a recipe needs Omri's decision, because it mixes C4.U's
ranking rule with GAP's count rule. It would need a new id and fresh evidence; the evidence here is inspected
development data.

Not run: Socratic. Its raw R1 inputs have since arrived, checked in 5ac998f4, so both representations can be run there
without a download.
