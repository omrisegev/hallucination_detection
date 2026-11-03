# One PRM x backbone cell: 16 channels + answer-z PRM + raw PRM, spectral count and neighbor fill (2026-11-03)

Protocol frozen first: `PROTOCOL.json`. Code: `run.py` (CPU, 106 s for 8 cells), chart `plot.py` ->
`01_auto18_spectral.png`. Frozen run: `run_frozen.log`. Afterwards I added post-hoc contrasts against AUTO18+GAP and
the PRM, then re-ran: `run.log`, `RESULTS.json`. The frozen numbers are unchanged. Parity: AUTO+GAP reproduces stage 8
in all 8 cells.

The cost is AUTO's: one backbone pass plus one PRM.
- **AUTO18:** L-SML over 18 signals: the 16 channels, the answer-z PRM, and the raw PRM (global, not answer-normalized).
  It is the ranking of every new arm.
- **Votes:** GAP votes for the 16 channels and the z PRM. For the raw PRM, raw > 0.5.
- **(a) SPEC18:** spectral count on the 18 votes.
- **(b') SPEC18G:** one vote per L-SML group (majority within the group), then spectral. The groups come from the data;
  no voter is protected.
- **+FILL:** one extra pass. An unflagged step next to a flag gets logit p + log rho per flagged neighbor. rho comes
  from transition rates estimated from the posterior without labels. The step is flagged if p' > 0.5.

PRMScore minus AUTO+GAP. Order in each cell: Qwen-7B / Qwen-72B / PURE / RLHFlow. 95% paired-bootstrap CIs are in
`RESULTS.json`. **Bold** = CI above 0.

| arm | PRMBench | Socratic |
|---|---|---|
| AUTO+GAP | 69.87 / 70.18 / 69.06 / 65.92 | 65.48 / 60.41 / 63.45 / 57.66 |
| AUTO18+GAP (ranking only) | **+0.93 / +1.65 / +0.58 / +0.49** | **+1.94** / −0.53 / **+1.58** / −0.05 |
| (a) SPEC18 | **+0.50** / +0.20 / −0.15 / −0.53 | **+3.43 / +1.58 / +2.50** / −1.05 |
| (a) + fill | −0.45 / −0.74 / −0.56 / −1.65 | **+4.45 / +3.31 / +2.55** / −2.26 |
| (b') SPEC18G | **+1.47 / +1.79 / +0.51 / +0.76** | **+2.51** / −0.26 / **+2.11** / −2.27 |
| (b') + fill | **+0.98 / +1.06 / +0.51 / +1.00** | **+5.22** / +0.39 / **+3.07** / −1.79 |

Within-AUC, AUTO → AUTO18:
- PRMBench: .824 → .837, .828 → .849, .799 → .813, .765 → .776.
- Socratic: .722 → .756, .661 → .653, .660 → .686, .595 → .596.

## Predeclared readings
- **Q1** (SPEC18 beats AUTO+GAP in at least 3/4 on both benchmarks): **not met.** PRMBench 1/4, Socratic 3/4.
- **Q2** (SPEC18G, at least 3/4 on both): **not met.** PRMBench 4/4, Socratic 2/4.
- **Q3** (fill beats its base, at least 3/4 on both): **not met.**
  - SPEC18: PRMBench 0/4, Socratic 2/4.
  - SPEC18G: PRMBench 1/4, Socratic **4/4** (+2.71 / +0.66 / +0.96 / +0.48).
- **Q4** (descriptive): AUTO18+GAP beats AUTO+GAP in 4/4 on PRMBench and 2/4 on Socratic.

## Post-hoc contrasts (added after reading the frozen run)
- **Count over the AUTO18 ranking alone (SPEC18G − AUTO18+GAP):**
  - PRMBench: +0.54 [+0.17, +0.90] / +0.15 / −0.07 / +0.27. On PRMBench, most of SPEC18G's gain is the ranking.
  - Socratic: +0.57 / +0.27 / +0.53 / −2.22.
- **Against the PRM alone on Socratic (+GAP):**
  - SPEC18G + fill on Qwen-7B: 70.69 against 69.49, **+1.21 [+0.60, +1.86]**. This is the first label-free
    single-cell arm above a strong PRM on Socratic.
  - For Qwen-72B and PURE every arm is still far below the PRM (−3.5 to −8.3).

## Reading
1. **Putting the raw PRM next to the z PRM helps, and here it helps consistently.**
   - On PRMBench this is the ranking: +0.5 to +1.7 in 4/4.
   - Replacing the z PRM with the raw one did not help (`auto_raw_prm_v1`). Having both does.
   - In 3 of the 4 PRMBench cells, L-SML put the two PRM versions in the same group (all but Qwen-72B).
   - The best PRMBench single cell is SPEC18G Qwen-72B at 71.97 (AUTO18+GAP 71.82). The 4-PRM ensemble REPLACE8 is
     72.15, at four times the cost.
2. **The spectral count with 18 votes overcounts on PRMBench:** 1.4–1.6 times the number of errors, because 16
   channels of one backbone are dependent. One vote per L-SML group fixes this (1.07–1.24 times), with no prior choice.
   On Socratic, where GAP undercounts (0.7–0.8 times), the same overcount helps.
3. **The neighbor fill works where the runs are strong and the count is too low.**
   - Socratic: true P(error | previous error) .63 against .25 after a correct step. The count is low.
   - PRMBench: .42 against .12. The count is already about at the number of errors, so adding flags hurts.
   - The label-free transition estimates are too low on Socratic (a .27–.53 against .63).
4. **RLHFlow on Socratic fails in every arm,** and on Socratic the strong PRMs alone remain hard to beat.

Caveats:
- Development data.
- The best Socratic cell and the contrasts against the PRM were picked after reading the results.
- No arm meets its predeclared reading on both benchmarks.

Files: `PROTOCOL.json`, `run.py`, `plot.py`, `RESULTS.json`, `01_auto18_spectral.png`, `run_frozen.log`, `run.log`.
