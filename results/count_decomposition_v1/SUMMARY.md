# Where is the gap to the true count: total budget or allocation across answers? (2026-11-03)

Diagnostic that uses labels; not a method. Protocol frozen first: `PROTOCOL.json`. Code: `decompose.py`, chart `plot.py`
-> `01_budget_vs_allocation.png`. CPU, 7 s. Ranking inside answers fixed (L-SML on 8 GAP votes); only how many steps
each answer gets changes. "Ours" = 4 raw PRM + 4 TELE GAP spectral count (raw_prm_count_socratic_v1 primary).
Parity: ours and GAP reproduce.

PRMScore pools all steps; F1 of the error class = 2 hits / (errors + flags). Budget = total flags; allocation = which
answers get them.

| | PRMBench | Socratic |
|---|---|---|
| GAP | 70.97 (budget 1.02 x errors) | 67.41 (0.65 x) |
| Ours | 72.15 (1.11 x) | 68.69 (0.74 x) |
| Ours, budget fixed to the true number of errors | 72.12 | 69.65 |
| Ours, best budget (grid, labels) | 72.16 (1.05 x) | 69.72 (1.05 x) |
| True allocation with our budget | 76.04 | 72.32 (*) |
| True counts (ceiling) | 76.15 | 75.96 |
| Spectral prevalence estimate / truth | .164 / .158 | .256 / .343 |

(*) The rescaled true allocation reached 6,124 flags instead of our 6,615 (rounding of small counts).

Share of the gap (true - ours) closed by fixing only the budget: PRMBench 0%, Socratic 13%. By fixing only the
allocation: PRMBench 97%, Socratic 50%.

## Reading
1. **On PRMBench the budget is already right.** Our total flags is within 11% of the number of errors, and the curve is
   flat between 1.0 and 1.15 x. The whole remaining gap (4 points) is which answers get the flags.
2. **On Socratic both matter.** The spectral fit under-estimates the error rate (.256 vs .343), so we flag 26% too few
   steps; fixing that alone gives +1.0. The allocation is still the larger part.
3. For both benchmarks the best budget is about 1.05 x the number of errors, for our allocation and the true one.
4. So the parameter to estimate better is the **relative number of errors per answer** (which answers are worse than
   others), plus the **global prevalence** where the voters are biased (Socratic). The exact count per answer, and
   per-answer calibration, are not needed as such.

Caveats: labels used for the oracle cells and the best budget; development data.

Files: `PROTOCOL.json`, `decompose.py`, `plot.py`, `RESULTS.json`, `01_budget_vs_allocation.png`, `run.log`.
