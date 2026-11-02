# 8 GAP-binarized voters on PRMBench: L-SML ensemble and label-free accuracy estimation (2026-11-02)

Protocol frozen first: `PROTOCOL.json`. Code: `ensemble.py`, `plots.py`. CPU, 6 s. Parity: AUTO reproduces stage 8 in
all 4 cells. Voters: GAP flags on each of 4 PRMs (Qwen-7B, Qwen-72B, PURE, RLHFlow) and on each backbone's TELE16.
The 4 cells share answers, steps and labels exactly (6,969 answers, 94,203 steps).

## Official PRMScore under GAP (`01_prmscore.png`)

| | PRM | TELE16 |
|---|---|---|
| Qwen-7B | 66.37 | 69.26 |
| Qwen-72B | 64.47 | 69.68 |
| PURE | 64.67 | 68.71 |
| RLHFlow | 59.39 | 66.17 |

| ensemble / reference | PRMScore | sensitivity | specificity | flags per answer |
|---|---|---|---|---|
| **L-SML of 8 (primary)** | **70.95** | .519 | .895 | 2.19 |
| L-SML, continuous tie-break | 70.97 | .518 | .896 | 2.19 |
| Majority vote of 8 | 71.38 | .490 | .914 | 1.92 |
| DS-EM of 8 | 70.93 | .495 | .907 | 2.01 |
| Best continuous AUTO (Qwen-72B, one backbone) | 70.18 | .542 | .877 | 2.45 |

Paired bootstrap (2,000): L-SML − best voter (TELE16 Qwen-72B) +1.26 [+0.78, +1.73]; − every voter > 0;
− majority vote −0.43 [−0.71, −0.14]; − DS-EM +0.02 [−0.34, +0.37]; − best AUTO +0.77 [+0.30, +1.23].
L-SML finds K = 2 groups, exactly {4 PRMs} and {4 TELE16}.

## Label-free estimation of each voter (`02_sensitivity.png`, `03_specificity.png`)

True step prevalence .140; spectral estimate .185, DS-EM .212.
- **PRM voters: DS-EM is accurate.** All 4 within .05 on both sensitivity and specificity (largest error .045).
- **TELE16 voters: both estimators overestimate.** Sensitivity by +.17 to +.21 (DS) and +.22 to +.26 (spectral),
  specificity by +.08 to +.09.
- Spectral: 0/8 voters within .05; DS-EM 4/8. Spearman of estimated vs true balanced accuracy .67 for both.
- **Why:** within each true class the 4 TELE16 votes correlate .42–.65 (the PRM votes .14–.51). The estimators assume
  conditional independence, read this shared agreement as accuracy, and inflate the TELE16 voters.

## Predeclared readings
- **R1** (ensemble beats the best single voter, CI above 0): **met** (+1.26).
- **R2** (ensemble beats majority vote, CI above 0): **not met** (−0.43; the majority vote is better).
- **R3** (an estimator within .05 for ≥ 6/8 voters): **not met** (DS-EM 4/8, spectral 0/8).

## Reading
1. **Combining binarized PRMs and telemetry across 4 models works:** every ensemble (L-SML, majority, DS) beats every
   single voter and the best one-backbone AUTO. Unlike the 2026-10-18 PRM-only run, the telemetry voters are the strong ones.
2. **The weighting adds nothing over equal votes:** majority vote is the best ensemble. L-SML's groups are correct
   (PRMs vs telemetry) but its weights do not improve on counting votes.
3. **Agreement estimates the PRMs' quality well but inflates the telemetry voters,** because the 4 TELE16 voters share
   errors. This is the conditional-independence failure seen in the ProcessBench pilot, now measured directly.

## Caveats
- The ensemble uses 4 backbones (4 model passes per answer); AUTO uses one. The comparison is not cost-matched.
- TELE16 and AUTO are label-free fits on the same data (transductive). Development data already inspected.
- The PRMScore axis in `01_prmscore.png` starts at 50.

## Post-hoc extension (Omri, 2026-11-02; not in the frozen protocol): `extension.py`, `EXTENSION.json`, `ext.log`

PRMScore under GAP (paired bootstrap, 2,000):

| arm | PRMScore | within-AUC |
|---|---|---|
| L-SML of 8 binary votes (primary above) | 70.95 | .833 |
| Majority vote of 8 binary votes | 71.38 | .830 |
| L-SML of the 8 continuous scores (no GAP before fusion) | 71.37 | .846 |
| Equal mean of the 8 continuous scores | **71.58** | **.847** |
| L-SML of all 52 signals (4 PRMs + 4 × 16 channels) | 70.45 | .823 |
| Equal mean of the 52 signals | 69.54 | .812 |

- **Continuous instead of binary:** L-SML +0.42 [+0.08, +0.78] over binary L-SML; ties binary majority (−0.00);
  equal mean is still higher than L-SML by 0.20 [0.05, 0.36].
- **52 flat signals:** −0.92 [−1.31, −0.53] below the continuous 8 (two-stage fusion is better); +0.91 over the 52
  equal mean. L-SML finds K = 8 groups of 3–16 signals.
- **Error count from the label-free estimates:** poor. DS-EM posterior sums give non-control count MAE 1.30–1.37
  (8 voters, 4 PRMs, 4 TELE16) and Spearman .07–.14 with the true count; GAP on majority 1.21; the constant k = 2
  gives 0.86. Prevalence is overestimated (.19–.21 vs .14). DS-EM on the 4 PRM votes alone estimates them badly
  (max sensitivity error .30), so the good PRM estimates above needed the telemetry voters beside them.
