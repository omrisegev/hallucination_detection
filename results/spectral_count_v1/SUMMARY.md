# Improving the spectral per-answer error count (2026-11-03)

Protocol frozen first: `PROTOCOL.json`. Code: `spec_count.py`, chart `plot.py` -> `01_gain_over_gap.png`. CPU, 912 s.
PRMBench, the 8 GAP voters of `binary_voters_ensemble_v1`; flags are always top-k of the same L-SML 8-vote ranking, so
only the count differs from GAP. Parity: GAP 70.97 and spectral + rounded sum 71.72 reproduce `prm_count.py`.

**Check made before freezing.** Label-free PACC with the spectral sensitivity/specificity returns exactly the spectral
prevalence (0.1846 for all 8 voters): the spectral estimates are solved from the same flag rates. PACC can only add
information with rates from labels.

## PRMScore minus GAP (label-free: all answers, 95% CI; labelled: mean of 20 test halves, wins vs GAP)

| count source | rounded sum | median | mode | expected F1 per answer | global threshold | local fdr 20% |
|---|---|---|---|---|---|---|
| Spectral, 8 voters | +0.74 [+0.40, +1.11] | +0.73 | +0.76 | +0.72 | +0.73 | +0.20 [-0.17, +0.57] |
| Spectral, TELE as one block | -0.43 [-0.82, -0.03] | -0.43 | -0.45 | -0.85 | -0.59 | -0.61 |
| Spectral + PACC prevalence, 200 labels | +0.71 (20/20) | +0.72 | +0.72 | +0.67 | +0.67 | +0.18 (16/20) |
| All rates from 200 labels | +0.79 (20/20) | +0.84 | +0.91 | +0.80 | +0.87 | +0.82 |

With 50 labels the labelled rows are the same to within 0.05. On the same test halves, spectral 8 + rounded sum is
+0.68 over GAP (71.65 vs 70.97).

## Predeclared readings
- R1 (the TELE block beats spectral 8): **not met**, it is worse by 1.17 [-1.50, -0.83].
- R2 (PACC with 200 labels beats spectral 8 in >= 16/20): **not met**, +0.03, 14/20.
- R3 (another conversion beats the rounded sum on spectral 8): **not met**; median, mode, expected F1 and the global
  threshold are all within +-0.02 (CIs around 0); local fdr is worse (-0.55).

## Reading
1. On the spectral estimate, the conversion method does not matter: four methods give the same count to within 0.02
   points. The rounded sum is enough.
2. PACC does not help. Its labelled prevalence (0.16) is closer to the truth than the spectral one (0.19), yet the
   score does not move: the count is limited by how little the votes say about each answer, not by the prevalence.
3. Even rates measured from labels add only +0.1 to +0.2 over the label-free spectral estimate. The label-free
   estimate is already close to what better rates can give with these 8 votes.
4. Merging the correlated TELE voters into one block hurts. Fewer voters means a coarser posterior (Spearman with the
   true count .09 vs .16).
5. The gap to the true-count ceiling stays about 4.4 points. More of it needs new information per answer, i.e. scores
   not normalized per answer (raw PRM probability, raw telemetry level). That is the next protocol; not run.

Caveats: development data already inspected; the spectral 8 + rounded sum starting point was selected post hoc and is
not confirmed by this experiment; labelled rows are a separate access level; the spectral posterior is not calibrated
(ECE .14, prevalence .19 vs .16 on the official pool).

Files: `PROTOCOL.json`, `spec_count.py`, `plot.py`, `RESULTS.json`, `LABELLED.csv`, `01_gain_over_gap.png`, `run.log`.
