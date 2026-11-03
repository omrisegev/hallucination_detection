# Splitting the flag budget across answers by a raw PRM answer-level signal (2026-11-03)

Protocol frozen first: `PROTOCOL.json`. Code: `alloc.py`, chart `plot.py` -> `01_answer_allocation.png`. CPU, 6 s.
Parity: the current method (REPLACE8: 4 raw PRM + 4 telemetry GAP votes, spectral count) and GAP reproduce on both
benchmarks. The ranking inside each answer is fixed; only how many steps each answer gets changes. Isolated arms use
exactly REPLACE8's total flags. Answer signal = per PRM, the sum of its raw error probability over the answer's steps
(no within-answer normalization), in units of that PRM's mean.

PRMScore minus the current method (paired bootstrap, 2,000 draws; Socratic grouped by source problem):

| allocation signal | PRMBench | Socratic |
|---|---|---|
| current method | 72.15 | 68.69 |
| GAP (own budget) | −1.18 [−1.54, −0.84] | −1.29 [−1.81, −0.77] |
| raw PRM vote count | −2.04 [−2.42, −1.67] | +1.71 [+1.25, +2.19] |
| mean of raw PRM probabilities | −1.48 [−1.84, −1.13] | **+2.08 [+1.64, +2.57]** |
| L-SML of raw PRM probabilities | −1.35 [−1.70, −1.00] | +1.77 [+1.29, +2.26] |
| L-SML, budget = spectral prevalence | −1.21 [−1.55, −0.86] | +1.80 [+1.33, +2.28] |
| L-SML, budget × 1.05 (label-selected) | −1.28 [−1.64, −0.94] | +2.29 [+1.80, +2.76] |
| true allocation (labels) | +3.88 | +3.63 |

Socratic mean allocation = 70.78 against GAP 67.41 (+3.37 [+2.81, +3.95]).

Spearman of the allocation signal with the true count (scored answers): PRMBench current .185, mean .206, L-SML .195,
votes .140; Socratic current .237, mean .531, L-SML .481, votes .431.

## Predeclared readings
- **A1** (L-SML allocation beats the current method on both): **not met.** It wins on Socratic (+1.77) and loses on
  PRMBench (−1.35).
- **A2** (L-SML beats the plain mean): **not met.** +0.13 [+0.01, +0.25] on PRMBench, −0.31 [−0.56, −0.05] on Socratic.
- **A3** (continuous probabilities beat binary votes): **met.** Mean − votes +0.56 on PRMBench, +0.37 on Socratic.

## Reading
1. **On Socratic the answer-level signal is the right idea.** Allocating by the raw PRM probabilities closes more than
   half the gap to the true allocation (+2.1 of +3.6), and beats GAP by 3.4 points. The answer-level signal there
   tracks the true count well (rho .53, vs .24 for the current allocation).
2. **On PRMBench it fails.** It is worse than the current allocation by 1.2–1.5 points, although its rank correlation
   with the true count is slightly higher (.21 vs .19). The rank correlation over answers is therefore not what decides
   PRMScore here. A post-hoc check (not predeclared): the summed raw probability follows answer length more
   (rho .33 with the number of steps) than the current allocation does (.12), while on PRMBench length barely predicts
   the count (.09). A per-step rate is far better correlated with the true error rate (.41). The cause is not established.
3. **L-SML does not add over averaging here**: 4 answer-level views, 2 groups, rank correlation with the mean .98 /
   .93. With so few views the estimate mostly reproduces the average.
4. The prevalence budget changes little (PRMBench −1.21 vs −1.35; Socratic +1.80 vs +1.77). The Socratic prevalence
   underestimate remains (.256 vs .343); ×1.05 gives +0.5 on Socratic and is label-selected.

So no single allocation wins on both benchmarks. The candidate per benchmark differs: current spectral count on PRMBench,
raw-probability allocation on Socratic.

Caveats: development data (PRMBench inspected; Socratic already used for confirmation runs); the true allocation and the
1.05 factor use labels; the length explanation is post-hoc.

Files: `PROTOCOL.json`, `alloc.py`, `plot.py`, `RESULTS.json`, `01_answer_allocation.png`, `run.log`.
