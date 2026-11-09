# PRM-anchored calibrated step probability on PRMBench (2026-11-09)

Development evidence; PRMBench, 4 PRMs, one PRM per cell. Design: `run.py` docstring (fixed before the run).
Same model as ProcessBench Step 526 (`../absolute_score_v1`); flags = steps with q > .5. A new fusion, not C4.U.

## Official PRMScore (within-AUC)

| rule | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| GLOBAL | 63.67 (0.773) | 68.79 (0.819) | 67.31 (0.798) | 45.66 (0.503) |
| ANSWERZ | 68.02 (0.820) | 70.01 (0.836) | 68.26 (0.808) | 44.24 (0.495) |
| PRM native | 65.49 (0.801) | 68.18 (0.795) | 65.31 (0.763) | 54.43 (0.662) |
| C4.U (frozen) | 71.44 (0.840) | 72.58 (0.853) | 69.94 (0.818) | 67.88 (0.790) |

## Paired bootstrap (question-grouped, as c4u_external_v1): PRMScore delta [95% CI]; within-AUC delta [95% CI]

| PRM | contrast | PRMScore | within-AUC |
|---|---|---|---|
| Qwen-7B | GLOBAL - PRM native | -1.82 [-2.38, -1.26] | -0.028 [-0.032, -0.023] |
| Qwen-7B | ANSWERZ - PRM native | +2.53 [+2.15, +2.96] | +0.019 [+0.016, +0.023] |
| Qwen-7B | GLOBAL - C4.U (frozen) | -7.77 [-8.31, -7.23] | -0.067 [-0.071, -0.061] |
| Qwen-7B | GLOBAL - ANSWERZ | -4.35 [-4.80, -3.90] | -0.047 [-0.051, -0.044] |
| Qwen-72B | GLOBAL - PRM native | +0.62 [+0.22, +1.01] | +0.024 [+0.020, +0.028] |
| Qwen-72B | ANSWERZ - PRM native | +1.84 [+1.53, +2.13] | +0.041 [+0.037, +0.044] |
| Qwen-72B | GLOBAL - C4.U (frozen) | -3.78 [-4.24, -3.31] | -0.034 [-0.038, -0.030] |
| Qwen-72B | GLOBAL - ANSWERZ | -1.22 [-1.55, -0.89] | -0.017 [-0.019, -0.015] |
| PURE | GLOBAL - PRM native | +1.99 [+1.46, +2.56] | +0.035 [+0.030, +0.039] |
| PURE | ANSWERZ - PRM native | +2.95 [+2.50, +3.42] | +0.045 [+0.040, +0.049] |
| PURE | GLOBAL - C4.U (frozen) | -2.63 [-3.10, -2.15] | -0.021 [-0.025, -0.016] |
| PURE | GLOBAL - ANSWERZ | -0.96 [-1.33, -0.59] | -0.010 [-0.013, -0.008] |
| RLHFlow | GLOBAL - PRM native | -8.77 [-9.55, -8.01] | -0.159 [-0.171, -0.149] |
| RLHFlow | ANSWERZ - PRM native | -10.19 [-10.90, -9.46] | -0.168 [-0.179, -0.157] |
| RLHFlow | GLOBAL - C4.U (frozen) | -22.22 [-23.06, -21.36] | -0.287 [-0.298, -0.277] |
| RLHFlow | GLOBAL - ANSWERZ | +1.42 [+1.17, +1.68] | +0.008 [+0.001, +0.016] |

## Flagging (official orientation, positive = VALID step: TPR = valid steps kept, FPR = erroneous steps missed; mean flags per answer; answers with no flag %; answers with an error that get >= 1 flag %)

| rule | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| GLOBAL | 90.30 / 64.30; 1.65; 37.6%; 69.3% | 90.65 / 53.62; 1.82; 30.4%; 77.4% | 88.92 / 53.50; 1.99; 22.9%; 82.3% | 89.43 / 95.92; 1.14; 3.4%; 96.7% |
| ANSWERZ | 92.35 / 58.86; 1.55; 23.9%; 82.0% | 92.67 / 55.17; 1.58; 26.8%; 80.5% | 89.87 / 53.22; 1.90; 11.2%; 91.8% | 91.50 / 99.00; 0.88; 2.1%; 97.7% |
| PRM native | 95.40 / 69.42; 1.04; 41.8%; 64.5% | 93.78 / 61.34; 1.36; 32.7%; 74.5% | 91.76 / 63.43; 1.52; 35.6%; 68.1% | 90.28 / 82.12; 1.32; 41.8%; 61.0% |
| C4.U (frozen) | 88.64 / 42.52; 2.23; 0.3%; 99.8% | 89.14 / 40.74; 2.21; 0.0%; 100.0% | 89.52 / 48.40; 2.03; 0.1%; 100.0% | 89.99 / 54.37; 1.87; 0.1%; 99.9% |
| truth | step error rate 0.158; error-free answers 13.4% | step error rate 0.158; error-free answers 13.4% | step error rate 0.158; error-free answers 13.4% | step error rate 0.158; error-free answers 13.4% |

## Fit (mean q vs mean PRM p; spread of the telemetry log-odds; steps whose flag differs from the PRM; EM iterations)

| arm | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| GLOBAL | q 0.127 vs p 0.101; sd 5.21; 9.4%; 36 | q 0.140 vs p 0.110; sd 3.22; 5.7%; 36 | q 0.160 vs p 0.154; sd 3.99; 10.2%; 79 | q 0.095 vs p 0.216; sd 7.68; 14.1%; 166 |
| ANSWERZ | q 0.128 vs p 0.101; sd 2.77; 6.6%; 50 | q 0.125 vs p 0.110; sd 2.02; 3.5%; 29 | q 0.161 vs p 0.154; sd 2.97; 9.0%; 46 | q 0.073 vs p 0.216; sd 13.77; 13.0%; 27 |

## Official categories (PRMScore per category)

| PRM | rule | NR | NCL | ES | SC | DC | CI | PS | DR | MS | Simplicity | Soundness | Sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen-7B | GLOBAL | 52.1 | 60.5 | 68.5 | 66.1 | 58.9 | 74.4 | 57.2 | 64.1 | 99.8 | 56.3 | 67.0 | 73.7 |
| Qwen-7B | ANSWERZ | 56.9 | 63.4 | 73.2 | 71.6 | 64.5 | 79.3 | 60.0 | 69.4 | 98.5 | 60.2 | 72.1 | 76.0 |
| Qwen-7B | PRM native | 49.0 | 54.9 | 71.7 | 67.3 | 66.4 | 78.5 | 57.8 | 69.1 | 99.9 | 52.0 | 71.0 | 75.6 |
| Qwen-7B | C4.U (frozen) | 71.5 | 72.9 | 73.9 | 71.9 | 71.2 | 77.7 | 65.5 | 68.6 | 89.9 | 72.2 | 73.7 | 74.7 |
| Qwen-72B | GLOBAL | 53.1 | 64.0 | 74.6 | 71.2 | 67.1 | 79.3 | 60.6 | 70.9 | 99.5 | 58.6 | 73.1 | 77.0 |
| Qwen-72B | ANSWERZ | 56.0 | 63.9 | 75.4 | 72.7 | 70.9 | 80.1 | 61.5 | 71.8 | 99.0 | 60.0 | 74.8 | 77.4 |
| Qwen-72B | PRM native | 50.4 | 58.7 | 73.7 | 71.1 | 72.1 | 78.5 | 60.3 | 71.2 | 99.4 | 54.6 | 73.8 | 77.0 |
| Qwen-72B | C4.U (frozen) | 74.4 | 72.9 | 74.4 | 73.0 | 73.4 | 77.7 | 66.0 | 70.5 | 90.9 | 73.6 | 74.6 | 75.8 |
| PURE | GLOBAL | 57.4 | 66.9 | 70.1 | 69.7 | 64.5 | 76.8 | 60.9 | 66.9 | 97.2 | 62.2 | 70.3 | 75.0 |
| PURE | ANSWERZ | 61.9 | 66.7 | 71.6 | 71.4 | 65.2 | 78.4 | 61.0 | 69.0 | 92.6 | 64.3 | 71.7 | 74.2 |
| PURE | PRM native | 49.1 | 55.1 | 71.1 | 68.9 | 64.0 | 76.9 | 60.3 | 69.3 | 97.9 | 52.1 | 70.2 | 75.8 |
| PURE | C4.U (frozen) | 71.9 | 70.7 | 69.5 | 72.2 | 72.7 | 75.3 | 63.6 | 66.0 | 90.3 | 71.3 | 72.4 | 73.3 |
| RLHFlow | GLOBAL | 45.7 | 40.8 | 44.2 | 45.8 | 46.5 | 46.5 | 46.9 | 44.9 | 96.5 | 43.3 | 45.7 | 62.8 |
| RLHFlow | ANSWERZ | 44.8 | 39.3 | 42.8 | 45.2 | 44.9 | 44.8 | 44.9 | 43.9 | 96.4 | 42.0 | 44.4 | 61.8 |
| RLHFlow | PRM native | 46.2 | 47.4 | 56.6 | 55.2 | 54.4 | 63.8 | 51.5 | 56.2 | 97.9 | 46.8 | 57.5 | 68.5 |
| RLHFlow | C4.U (frozen) | 68.8 | 69.5 | 66.6 | 69.9 | 71.6 | 70.6 | 63.5 | 63.1 | 93.8 | 69.1 | 69.7 | 73.5 |

## Reading

1. **Against the PRM alone, PRMScore.**
   - With answer-z telemetry (ANSWERZ) the score is above the PRM on 3 of 4 PRMs: +2.5 / +1.8 / +3.0, all significant.
   - With un-normalized telemetry (GLOBAL) it is above on 2 of 4: Qwen-72B +0.6 and PURE +2.0.
   - Both arms lose on RLHFlow: -8.8 and -10.2.
2. **Against frozen C4.U.** Both arms are below C4.U on all 4 PRMs. GLOBAL is 2.6 to 7.8 points below, and 22.2 below
   on RLHFlow. C4.U stays the PRMBench reference.
3. **Un-normalized versus answer-z is the reverse of ProcessBench.**
   - On PRMBench answer-z is better on 3 of 4 PRMs: Qwen-7B by 4.4, Qwen-72B by 1.2 and PURE by 1.0.
   - On ProcessBench (Step 526) un-normalized was better on 4 of 4.
   - This fits Step 523's reading: the un-normalized information is mostly answer-level ("does this answer have an
     error"). That helps ProcessBench's "no error" decision. It does not help PRMBench, which scores every step.
4. **"No error" is over-used on PRMBench.**
   - GLOBAL leaves 37.6 / 30.4 / 22.9% of answers without a flag on the first three PRMs. The truth is 13.4%.
   - The PRM alone does the same: 41.8 / 32.7 / 35.6%.
   - C4.U flags at least one step in almost every answer (0.0-0.3%). That costs little here, because 86.6% of PRMBench
     answers contain an error.
5. **RLHFlow fails for the same reason as on ProcessBench.**
   - The telemetry log-odds spread is very large (sd 7.7 / 13.8 logit). It overrides the PRM prior.
   - The mean posterior falls to .095 / .073, against a PRM mean of .216. About 96-99% of the erroneous steps are
     predicted valid.
   - The PRM-anchored prior does not hold the fit in place when the PRM itself is weak.
