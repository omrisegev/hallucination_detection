# Are our step scores probabilities, and can a probability choose how many steps to flag? (2026-11-02)

Protocol frozen first: `PROTOCOL.json`. Code: `calib.py`. CPU, 412 s. PRMBench, the 8 sources of
`binary_voters_ensemble_v1`. Parity: DS8 under GAP (70.93) and LSML8_cont under GAP (71.37) reproduce the earlier run.

## Stage 1: calibration (gate: ECE <= .03, |prevalence error| <= .02, |count bias| <= .30)

| source | access | ECE | estimated / true error rate | count bias (steps per answer) | passes |
|---|---|---|---|---|---|
| DS8 (Dawid-Skene posterior) | label-free | .147 | .212 / .158 | +0.73 | no |
| DS8 + EMQ | label-free | .147 | .212 / .158 | +0.73 | no (fixed point of DS8, as expected) |
| DS8 + PACC prior shift | label-free | .144 | .209 / .158 | +0.68 | no |
| 2-component mixture on L-SML score | label-free | .276 | .433 / .158 | +3.70 | no |
| 2-component full-covariance mixture on the 8 scores | label-free | .404 | .558 / .158 | +5.37 | no |
| Platt on L-SML score, 50 labelled answers | labelled | .023 | -.001 error | -0.01 | yes (10/20 reps) |
| Platt on L-SML score, 200 labelled answers | labelled | .016 | -.003 error | -0.04 | yes (18/20 reps) |

C1 (some label-free source passes): **not met.** The mixtures split the data into two near-equal halves, not into
error/correct.

## Stage 2: conversions on the calibrated (Platt) probabilities, test half, 20 repetitions

PLATT_200, PRMScore (mean over repetitions); GAP on the same score = 71.64:

| conversion | PRMScore | minus GAP | wins vs GAP | count MAE |
|---|---|---|---|---|
| EPRM_GLOBAL_MIN1 | 70.18 | -1.46 | 0/20 | 1.25 |
| EF1_ANSWER | 69.95 | -1.69 | 0/20 | 1.22 |
| EPRM_GLOBAL (primary) | 69.89 | -1.75 | 0/20 | 1.28 |
| PCC (rounded sum) | 68.48 | -3.16 | 0/20 | 1.21 |
| Poisson-binomial median / mode | 68.39 / 68.30 | -3.25 / -3.35 | 0/20 | 1.21 / 1.20 |
| local fdr 10% / 20% | 67.85 | -3.80 | 0/20 | 1.17 |
| GAP | 71.64 | 0 | - | 1.14 |

PLATT_50 is the same to within 0.1. C3: **not met** (0/20).

## Why: the probability is calibrated on average, not per answer (post-hoc diagnostic)
Platt on all labels, Spearman over non-control answers: sum of p vs the true error count **.08**; sum of p vs the number
of steps **.99**. The fused score is built from answer-z scores, so every answer has the same score distribution and
the expected count is essentially a fraction of the answer's length. GAP's own count is also weak (.13 vs truth), but
it uses the shape inside the answer, which the per-step probability does not.

## Reading
1. None of the label-free sources is a probability. Assuming conditional independence (DS) inflates the error rate;
   the mixtures do not find the error/correct split at all.
2. With ~50 labels a probability is easy to get (Platt), but it does not help count, because the score has been
   normalized per answer. Calibration on average is not the property that counting needs: it needs the probability to
   rise in answers with more errors.
3. Next direction for the count: a score that keeps answer-level information (the raw PRM probability and raw
   telemetry level, before answer-z), calibrated, and only then the conversions. Not run.

Caveats: development data already inspected; Platt is a labelled access level; the diagnostic in "Why" was not in the
protocol.

Files: `PROTOCOL.json`, `calib.py`, `STAGE1.json`, `STAGE2.json`, `RELIABILITY.json`, `PLATT.csv`, `run.log`.
