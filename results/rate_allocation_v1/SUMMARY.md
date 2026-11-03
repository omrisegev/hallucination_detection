# Per-step rate of raw PRM error probability as the allocation signal (2026-11-03)

Protocol frozen first: `PROTOCOL.json`. Code: `rate.py`, chart `plot.py` -> `01_rate_allocation.png`. CPU, 8 s.
Everything as `answer_allocation_v1`: same within-answer ranking, the same budget as the current method (REPLACE8),
only the split across answers changes. Parity: current method, GAP and the sum signal reproduce. The rate signal = per
PRM, the mean raw error probability over the answer's steps (does not grow with length), averaged over the 4 PRMs.

PRMScore minus the current method (paired bootstrap, 2,000 draws; Socratic grouped by source problem):

| allocation signal | PRMBench | Socratic |
|---|---|---|
| current method | 72.15 | 68.69 |
| same k per answer (control) | −0.50 [−0.84, −0.15] | −0.34 [−0.81, +0.13] |
| answer length (control) | −4.55 [−5.02, −4.06] | +0.09 [−0.40, +0.56] |
| sum of raw PRM probabilities (previous run) | −1.48 [−1.84, −1.13] | +2.08 [+1.64, +2.57] |
| per-step rate, mean of 4 | −1.46 [−1.86, −1.05] | +2.01 [+1.54, +2.49] |
| per-step rate, L-SML | −1.43 [−1.86, −1.02] | +1.90 [+1.43, +2.39] |
| per-step rate, prevalence budget | −1.15 [−1.55, −0.78] | +2.05 [+1.59, +2.53] |
| true allocation (labels) | +3.88 | +3.63 |

Rate − sum: PRMBench +0.03 [−0.33, +0.38], Socratic −0.07 [−0.34, +0.18].

Spearman with the true count / true per-step error rate (PRMBench): sum .21 / −.07, rate .11 / .40, current .19 / .06.

## Predeclared readings
R1 (rate beats the current method on PRMBench), R2 (on both), R3 (rate beats sum on PRMBench) and R4 (L-SML beats
the mean of the rate): **none met.**

## Reading
1. **Removing length does not fix PRMBench.** Rate and sum give the same PRMScore (70.70 vs 70.67). The rate does
   track the per-step error rate (.40), but that is not the count: on PRMBench the count is not predicted by either
   (Spearman .11 / .21).
2. **On PRMBench no raw-PRM allocation beats even the same k for every answer** (71.65, +0.96 over the rate). The
   current spectral count is only 0.5 above that control. So on PRMBench we have no label-free answer-level signal
   that tells which answers have more errors; the 3.9-point ceiling needs information we do not yet have.
3. **On Socratic sum and rate are equivalent** (+2.0 to +2.1 over the current method), so the gain there is the raw PRM
   signal itself, not length. Length alone gives nothing there (+0.09).
4. L-SML over 4 answer-level views again does not add over the mean.

Caveats: development data; the rate idea came from a post-hoc look at PRMBench in `answer_allocation_v1`.

Files: `PROTOCOL.json`, `rate.py`, `plot.py`, `RESULTS.json`, `01_rate_allocation.png`, `run.log`.
