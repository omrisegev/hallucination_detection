# Probabilistic neighbor fill (HMM) on the locked recipe (2026-11-04)

Protocol frozen first: `PROTOCOL.json`. Code: `hmm.py` (forward-backward and EM), `test_hmm.py` (synthetic check:
EM recovers a, b; with independent steps the posterior equals naive Bayes to 2e-16; PASS), `run.py` (CPU, 102 s),
chart `plot.py` -> `01_hmm_fill.png`. Parity: the recipe and the naive fill reproduce `auto18_spectral_v1` in all 8 cells.

**The model.** Each answer is a 2-state chain over its steps: error or correct.
- **Emissions:** the recipe's own spectral fit on the group votes, kept fixed.
- **Fitted by label-free EM:** pi, a = P(error | previous error) and b = P(error | previous correct).
- **Output:** forward-backward gives q_n = P(error at step n | all the answer's votes).

**The arms:**
- **HMM_COUNT:** k = round(sum q) per answer; flags by the recipe ranking.
- **HMM_RANK:** the same k; flags by q.
- **HMM_MAP:** flag every step with q > 0.5.

PRMScore minus the recipe. Order in each cell: Qwen-7B / Qwen-72B / PURE / RLHFlow. 95% CIs are in `RESULTS.json`.

| arm | PRMBench | Socratic |
|---|---|---|
| recipe | 71.33 / 71.97 / 69.57 / 66.69 | 67.99 / 60.15 / 65.56 / 55.39 |
| naive fill | −0.49 / −0.73 / 0.00 / +0.23 | +2.71 / +0.66 / +0.96 / +0.48 |
| HMM_COUNT | +0.02 / −0.16 / +0.12 / +0.20 | −0.07 / +0.14 / +0.08 / −0.09 |
| HMM_RANK | −0.84 / −1.06 / −0.37 / −3.84 | **+3.19 / −0.07 / +1.34** / −3.85 |
| HMM_MAP | −0.77 / −0.79 / +0.05 / −3.66 | **+3.20** / −1.18 / **+1.39** / −3.15 |

**Fitted transitions.** EM's a against the label-derived a:
- PRMBench: .62 / .53 / .48 / .35 against .42.
- Socratic: .67 / .33 / .36 / .28 against .63.

pi comes out about .01, except for RLHFlow (.44 / .32). The log-likelihood rises monotonically in all 8 cells.

## Predeclared readings
H1, H2 and H3 are **not met.** Each needed the arm to win on Socratic in at least 3/4 PRMs and not to lose on PRMBench
in at least 3/4.
- HMM_COUNT: Socratic 0/4, PRMBench not worse 3/4.
- HMM_RANK: Socratic 2/4, PRMBench 0/4.
- HMM_MAP: Socratic 2/4, PRMBench 1/4.

## Reading
1. **The HMM barely changes the count.** The mean q (.14–.27) is close to the spectral prevalence (.12–.26). HMM_COUNT
   is a tie everywhere (±0.2), so the reason the hard fill helped Socratic is not that the count goes up "correctly".
2. **The HMM works through the ranking, where the transition estimate is good.**
   - Socratic Qwen-7B (EM a .67, true .63): within-AUC .756 → .801 and +3.2 points, also +0.5 over the hard fill.
   - Socratic PURE: within-AUC .686 → .774 and +1.3 points.
3. **Where EM misses a, the HMM ranking hurts.**
   - It hurts where a is too high: PRMBench Qwen-7B and Qwen-72B.
   - It hurts where the emissions are weak, e.g. RLHFlow, −3.8 on both benchmarks. There EM gives pi .3–.4, i.e. the
     chain explains the votes with a different structure.
4. **The PRMBench result fits the benchmark.** PRMBench errors are inserted perturbations with short runs, and its
   ranking already works without neighbors. Socratic's runs are long (a .63).

**Bottom line.** The probabilistic fill is the right mechanism where its transitions are estimated well, but the EM
estimate is not reliable across cells, so it is not a recipe component yet. The next lever would be a more robust
transition estimate. For example, constrain a and b to be shared across the 4 PRMs of one benchmark; this is label-free,
but it uses the other cells. Another option is a check that switches the HMM ranking off when EM's pi is far from the
first-step prevalence. Neither is tested.

Caveats: development data. The group votes are not conditionally independent, so the emissions are over-confident.

Files: `PROTOCOL.json`, `hmm.py`, `test_hmm.py`, `run.py`, `plot.py`, `RESULTS.json`, `01_hmm_fill.png`, `run.log`.
