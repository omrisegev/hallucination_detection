# Negative result: C12, global-threshold votes and an answer-level count instead of GAP

**Hypothesis (one sentence):** Replacing the per-answer GAP vote quota with one global threshold per channel makes each channel's psi and eta constant across answers. Then (a) the label-free prevalence estimate stops depending on the threshold, and (b) an answer-level error rate (Beta-Binomial) splits the errors across answers better than the flat count.
**Date / step:** 2026-11-04, Step 503
**Benchmark / population:** the same evaluation rows as C10 (`orientation_c10`).
- **Cells:** PRMBench, 4 PRMs, representation R1 plus R0 as a bridge, true step error rate .158; Socratic, 4 PRMs, R0 only, true rate .343. Rates from `RESULTS.json` `_label`.
- **Grid:** 7 thresholds q in {.5, .6, .7, .75, .8, .85, .9}.
- **Curves:** 20 label-free curves. 12 cell-representations use votes on the per-answer-z values. The 8 PRMBench runs also use votes on global values.
- **Bootstrap:** paired, `E.boot_weights`, 2000 draws, Socratic grouped by source problem.
- **Fixed before the run:** the threshold rule was committed before any real-data run, in `PROTOCOL.md`, commit 03d06736.

## Arms compared

PRMScore / within-AUC, from `RESULTS.json`. ProcessBench is out of scope here, so its column is replaced by Socratic. The pre-declared rule found a threshold in only 1 of 20 curves. **Every candidate number is therefore the best over the 7 thresholds, a labelled diagnostic (selected on the labels, optimistic).** The one exception is Socratic RLHFlow, where the rule chose q=.75.

| arm | what it is | PRMBench R1, Qwen-7B / 72B / PURE / RLHFlow | Socratic R0, same order | vs reference |
|---|---|---|---|---|
| reference: C10, min k = 0 | adopted carry: GAP votes, spectral fit, k = round(sum posterior) | 71.47/.843, 73.06/.855, 69.93/.818, 67.20/.782 | 72.69/.828, 60.14/.658, 67.38/.749, 55.87/.591 | — |
| simple control: AUTO+GAP | advisors' reference | 69.87, 70.18, 69.06, 65.92 | 65.48, 60.41, 63.45, 57.66 | C10 minus AUTO: +1.61/+2.88/+0.87/+1.27; Socratic +7.21/−0.27/+3.92/−1.79 |
| A1: global threshold on per-answer-z values, flat count | best q: .8/.8/.8/.75 on PRMBench, .7/.7/.7/.6 on Socratic | 68.14/.840, 69.94/.857, 66.95/.814, 64.16/.780 | 71.23/.802, 61.50/.647, 67.49/.723, 57.06/.588 | −3.33/−3.12/−2.98/−3.04; Socratic −1.46/+1.36/+0.11/+1.19 |
| A2: A1 plus answer-level count | identical to A1 in every cell, because the between-answer share rho < 0 gives kappa = inf | = A1 | = A1 | 0 |
| A3flat: global values for the votes, PRMBench only | best q .85/.8/.8/.8 | 68.64/.838, 71.70/.855, 68.83/.811, 64.93/.764 | — | −2.83/−1.36/−1.10/−2.27 |
| A3: A3flat plus answer-level count | same fit, Beta-Binomial count | count error up by +0.03 to +0.33 steps per answer over all q | — | worse than A3flat |

**Win/loss record:** best-q A1 against C10 goes 0-4 on PRMBench R1, 0-4 on PRMBench R0 (−2.77/−3.07/−2.48/−2.87) and 2-1-1 on Socratic. Best-q A3flat goes 0-8 on PRMBench, R1 and R0 together; R0: −2.66/−1.56/−1.11/−2.33. The only selected-q paired CI is Socratic RLHFlow, A1 minus C10: +0.31 [−0.11, 0.73]. It includes 0.

## Three plausible reasons it failed

1. **The two-class model does not fit continuous channels under a global threshold.**
   - **What the curves show:** the estimated error rate follows the vote rate 1−q in 19 of 20 curves. For example, PRMBench Qwen-7B R1 gives .397 at 1−q=.5 and .114 at 1−q=.1 (`RESULTS.json` `_curve`, chart `01_prevalence_vs_threshold.png`).
   - **The likely mechanism:** the latent class becomes "the top 1−q of a shared continuous factor", not the error class.
   - **This is not new:** it matches Steps 451, 457 and 459, the stage-1 threshold curve and stage-2 model M1.
   - **What this means for GAP:** its threshold dependence is not only an artifact of GAP. GAP's per-answer shape rule happens to define a class that is closer to the errors.
2. **Per-answer z in the vote input erases the answer-level error rate.**
   - The between-answer share rho is negative in all 12 per-answer-z curves, from −0.29 to −0.05 (`_curve`, `rho`). Centering inside the answer makes the steps of one answer negatively dependent.
   - So kappa is not identifiable on this representation, and A2 collapses to A1.
3. **On global values the answer heterogeneity exists but is not about errors.**
   - rho is +0.03 to +0.19 on PRMBench.
   - Yet the Beta-Binomial count makes the mean |k − true count| worse in all 8 global curves at every q, by +0.03 to +0.33 (`diag_bb.mae_k − diag_flat.mae_k`). A shared non-error answer effect is the likely cause, inferred and not separated here.

## Verdict
- [ ] closes the DIRECTION (the idea cannot work under this access/contract)
- [x] closes this IMPLEMENTATION only (roster, lambda, readout, bank); the idea stays open

What failed is one global quantile threshold per channel, plus a Beta-Binomial count with kappa from cross-step moments, on these 18 channels. The goal of making the vote layer consistent with the latent-class model is not tested by it, because the threshold-set class size (reason 1) would affect any fixed-quantile rule.

## What would reopen it

A vote rule whose class size is not fixed by a chosen threshold. Examples:
- each channel's own one-dimensional two-component split;
- a vote model with an explicit continuous step-level factor;
- a representation that keeps the answer level while modelling a non-error answer effect.

Any of these should flatten the label-free curve in a fixed rule before PRMScore is looked at.

**Source files:**
- `RESULTS.json`, `run.log`, `01_prevalence_vs_threshold.png`;
- `PROTOCOL.md` (rule fixed in commit 03d06736);
- `run.py`, `answer_prev.py`, `test_answer_prev.py` (simulation checks PASS).

The results come from `python run.py`. Checked: 12 / 12 cell-representations and 20 / 20 curves. C10 parity was asserted in 12 / 12.
