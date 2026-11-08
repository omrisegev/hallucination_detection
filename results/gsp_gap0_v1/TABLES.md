# GAP that can flag nothing: results (2026-11-08)

Development evidence: all 16 cells were inspected before. Label-free fits; labels only score. Protocol (written
before the run): `PROTOCOL.md`. Numbers: `RESULTS.json`; gates: `PARITY.json`.

## 0. Reading

Cells are written Qwen-7B / Qwen-72B / PURE / RLHFlow.

**The diagnosis holds for "no error".** Once GAP can flag nothing, the recipe says "no error" on ProcessBench.
- **Answers with count 0.** Frozen C4.U gives 0.0-0.3%. The variants give:
  - GAP0-fixed: 38.1 / 33.4 / 19.3%;
  - ABS-fixed: 38.5 / 31.0 / 13.6%.

  The truth is 34.7%.
- **The recipe's own count, F1.** It moves from 1.3 / 0.9 / 0.5 / 0.0 to:
  - ABS-fixed: 66.1 / 74.0 / 33.6 / 6.2;
  - GAP0-fixed: 63.5 / 65.9 / 44.2 / 0.0.

**It does not solve the whole problem.** No variant is consistent across the four benchmarks.

- **GAP0-median** (GAP and above the cell median).
  - It is level with frozen C4.U on PRMBench (71.63 / 72.53 / 70.04 / 67.75), Socratic and Hard2Verify, within 2
    points.
  - The median floor is too low to help on ProcessBench: 49.9 / 45.1 / 8.1 / 0.0.
- **GAP0-fixed** (GAP and above the fixed-point quantile).
  - It helps ProcessBench, but loses on PRMBench (−2.7 / −1.4 / −2.2 / −2.2).
  - It loses heavily on Hard2Verify (−23.7 / −14.7 / −9.5 / +1.5).
  - It loses on Socratic Qwen-72B (−12.0) and RLHFlow (−18.9).
- **ABS-fixed** (absolute level only, no GAP).
  - It is the best on the Qwen ProcessBench cells and gains +25.8 on Hard2Verify RLHFlow.
  - It loses on PRMBench (−3.4 / −3.5 / −1.1 / −5.3), Socratic Qwen-7B (−20.2) and Socratic RLHFlow (−16.1).

**Against the references on ProcessBench.** No variant reaches the PRM alone. The closest are ABS-fixed −6.8
[−8.3, −5.3] on Qwen-7B and −4.2 [−5.3, −3.1] on Qwen-72B. No variant reaches GSP with the PRM's gate and count on the
Qwen PRMs either (ABS-fixed −3.5 and −1.6, both significant). On PURE, GAP0-fixed ties it: +1.6 [−1.3, +4.8].

**The estimation problem elsewhere is not GAP's forced flag.**
- **Hard2Verify under-count.** The estimated step prevalence stays .16-.21 against a true .40 in every variant
  (RLHFlow aside). ABS-fixed does recover the share of answers with no flag (20.9 / 35.6 / 21.5% vs 23.2% true), but
  the count per answer stays about half the truth.
- **Socratic.** The under-count stays as well (.18-.30 vs .34).
- **PRMBench.** The estimate was already close (.15-.18 vs .158), and GAP0-median keeps it.
- **RLHFlow.** It gets an estimate above .5 in several cells (.81-.85). This is the known missing label-switch guard,
  a separate problem.

**The fixed point is not a stable estimator.**
- 19 of 32 fixed-point runs stop at the 100-iteration cap.
- Most settle into a small two-value oscillation (e.g. .1113 ↔ .1122).
- Hard2Verify Qwen-7B under GAP0-fixed swings between .054 and .095.

## 1. Estimation: estimated vs true error rate

PRMBench / Socratic / Hard2Verify: step prevalence (estimated / true), flags per answer vs true errors per answer,
share of answers with no flag vs truly error-free, and mean |flags - true errors| per answer.

### PRMBench

| PRM | method | prevalence est / true | flags / true errors per answer | no-flag / error-free answers | count MAE |
|---|---|---|---|---|---|
| Qwen-7B | C4.U (frozen) | 0.181 / 0.158 | 2.23 / 1.89 | 11.1% / 13.4% | 1.03 |
| Qwen-7B | GAP0-median | 0.173 / 0.158 | 2.17 / 1.89 | 12.0% / 13.4% | 1.02 |
| Qwen-7B | GAP0-fixed | 0.106 / 0.158 | 1.35 / 1.89 | 24.4% / 13.4% | 1.02 |
| Qwen-7B | ABS-fixed | 0.226 / 0.158 | 2.89 / 1.89 | 19.9% / 13.4% | 1.76 |
| Qwen-72B | C4.U (frozen) | 0.181 / 0.158 | 2.21 / 1.89 | 10.9% / 13.4% | 0.98 |
| Qwen-72B | GAP0-median | 0.180 / 0.158 | 2.22 / 1.89 | 11.0% / 13.4% | 0.99 |
| Qwen-72B | GAP0-fixed | 0.111 / 0.158 | 1.42 / 1.89 | 19.7% / 13.4% | 0.95 |
| Qwen-72B | ABS-fixed | 0.268 / 0.158 | 3.42 / 1.89 | 12.5% / 13.4% | 1.87 |
| PURE | C4.U (frozen) | 0.167 / 0.158 | 2.03 / 1.89 | 10.9% / 13.4% | 0.96 |
| PURE | GAP0-median | 0.158 / 0.158 | 1.94 / 1.89 | 11.1% / 13.4% | 0.94 |
| PURE | GAP0-fixed | 0.106 / 0.158 | 1.35 / 1.89 | 20.6% / 13.4% | 0.99 |
| PURE | ABS-fixed | 0.190 / 0.158 | 2.42 / 1.89 | 13.9% / 13.4% | 1.30 |
| RLHFlow | C4.U (frozen) | 0.152 / 0.158 | 1.87 / 1.89 | 11.0% / 13.4% | 0.93 |
| RLHFlow | GAP0-median | 0.143 / 0.158 | 1.77 / 1.89 | 11.1% / 13.4% | 0.91 |
| RLHFlow | GAP0-fixed | 0.164 / 0.158 | 2.02 / 1.89 | 12.1% / 13.4% | 1.03 |
| RLHFlow | ABS-fixed | 0.270 / 0.158 | 3.38 / 1.89 | 13.2% / 13.4% | 2.01 |

### Socratic

| PRM | method | prevalence est / true | flags / true errors per answer | no-flag / error-free answers | count MAE |
|---|---|---|---|---|---|
| Qwen-7B | C4.U (frozen) | 0.316 / 0.343 | 2.75 / 2.98 | 0.0% / 0.2% | 1.14 |
| Qwen-7B | GAP0-median | 0.301 / 0.343 | 2.62 / 2.98 | 0.0% / 0.2% | 1.14 |
| Qwen-7B | GAP0-fixed | 0.238 / 0.343 | 2.08 / 2.98 | 4.1% / 0.2% | 1.28 |
| Qwen-7B | ABS-fixed | 0.776 / 0.343 | 6.70 / 2.98 | 0.0% / 0.2% | 3.74 |
| Qwen-72B | C4.U (frozen) | 0.186 / 0.343 | 1.60 / 2.98 | 3.7% / 0.2% | 1.51 |
| Qwen-72B | GAP0-median | 0.181 / 0.343 | 1.56 / 2.98 | 5.1% / 0.2% | 1.54 |
| Qwen-72B | GAP0-fixed | 0.077 / 0.343 | 0.64 / 2.98 | 43.4% / 0.2% | 2.35 |
| Qwen-72B | ABS-fixed | 0.192 / 0.343 | 1.63 / 2.98 | 18.1% / 0.2% | 1.52 |
| PURE | C4.U (frozen) | 0.218 / 0.343 | 1.87 / 2.98 | 1.3% / 0.2% | 1.38 |
| PURE | GAP0-median | 0.211 / 0.343 | 1.82 / 2.98 | 2.4% / 0.2% | 1.40 |
| PURE | GAP0-fixed | 0.156 / 0.343 | 1.30 / 2.98 | 17.1% / 0.2% | 1.76 |
| PURE | ABS-fixed | 0.204 / 0.343 | 1.73 / 2.98 | 16.6% / 0.2% | 1.57 |
| RLHFlow | C4.U (frozen) | 0.123 / 0.343 | 1.11 / 2.98 | 16.7% / 0.2% | 1.97 |
| RLHFlow | GAP0-median | 0.087 / 0.343 | 0.87 / 2.98 | 26.2% / 0.2% | 2.15 |
| RLHFlow | GAP0-fixed | 0.813 / 0.343 | 6.99 / 2.98 | 0.1% / 0.2% | 4.02 |
| RLHFlow | ABS-fixed | 0.697 / 0.343 | 6.26 / 2.98 | 0.1% / 0.2% | 3.37 |

### Hard2Verify

| PRM | method | prevalence est / true | flags / true errors per answer | no-flag / error-free answers | count MAE |
|---|---|---|---|---|---|
| Qwen-7B | C4.U (frozen) | 0.176 / 0.401 | 1.69 / 3.86 | 1.1% / 23.2% | 3.03 |
| Qwen-7B | GAP0-median | 0.177 / 0.401 | 1.73 / 3.86 | 2.8% / 23.2% | 3.00 |
| Qwen-7B | GAP0-fixed | 0.068 / 0.401 | 0.54 / 3.86 | 60.5% / 23.2% | 3.59 |
| Qwen-7B | ABS-fixed | 0.206 / 0.401 | 1.91 / 3.86 | 20.9% / 23.2% | 3.21 |
| Qwen-72B | C4.U (frozen) | 0.177 / 0.401 | 1.65 / 3.86 | 0.0% / 23.2% | 2.95 |
| Qwen-72B | GAP0-median | 0.160 / 0.401 | 1.55 / 3.86 | 2.8% / 23.2% | 3.03 |
| Qwen-72B | GAP0-fixed | 0.089 / 0.401 | 0.76 / 3.86 | 38.4% / 23.2% | 3.36 |
| Qwen-72B | ABS-fixed | 0.172 / 0.401 | 1.44 / 3.86 | 35.6% / 23.2% | 3.34 |
| PURE | C4.U (frozen) | 0.201 / 0.401 | 1.89 / 3.86 | 0.6% / 23.2% | 2.94 |
| PURE | GAP0-median | 0.175 / 0.401 | 1.68 / 3.86 | 2.8% / 23.2% | 3.03 |
| PURE | GAP0-fixed | 0.130 / 0.401 | 1.18 / 3.86 | 23.2% / 23.2% | 3.23 |
| PURE | ABS-fixed | 0.201 / 0.401 | 1.80 / 3.86 | 21.5% / 23.2% | 3.23 |
| RLHFlow | C4.U (frozen) | 0.850 / 0.401 | 8.24 / 3.86 | 0.0% / 23.2% | 4.54 |
| RLHFlow | GAP0-median | 0.842 / 0.401 | 8.17 / 3.86 | 0.0% / 23.2% | 4.44 |
| RLHFlow | GAP0-fixed | 0.839 / 0.401 | 8.07 / 3.86 | 0.0% / 23.2% | 4.37 |
| RLHFlow | ABS-fixed | 0.569 / 0.401 | 5.24 / 3.86 | 0.0% / 23.2% | 3.12 |

### ProcessBench (only the first error is labelled)

| PRM | method | step prevalence est | answers with count 0 / truly correct | flags per answer |
|---|---|---|---|---|
| Qwen-7B | C4.U (frozen) | 0.271 | 0.3% / 34.7% | 2.04 |
| Qwen-7B | GAP0-median | 0.202 | 16.7% / 34.7% | 1.50 |
| Qwen-7B | GAP0-fixed | 0.139 | 38.1% / 34.7% | 1.02 |
| Qwen-7B | ABS-fixed | 0.224 | 38.5% / 34.7% | 1.67 |
| Qwen-72B | C4.U (frozen) | 0.248 | 0.2% / 34.7% | 1.86 |
| Qwen-72B | GAP0-median | 0.213 | 13.0% / 34.7% | 1.58 |
| Qwen-72B | GAP0-fixed | 0.135 | 33.4% / 34.7% | 1.01 |
| Qwen-72B | ABS-fixed | 0.252 | 31.0% / 34.7% | 1.89 |
| PURE | C4.U (frozen) | 0.254 | 0.1% / 34.7% | 1.91 |
| PURE | GAP0-median | 0.253 | 1.7% / 34.7% | 1.91 |
| PURE | GAP0-fixed | 0.178 | 19.3% / 34.7% | 1.32 |
| PURE | ABS-fixed | 0.318 | 13.6% / 34.7% | 2.39 |
| RLHFlow | C4.U (frozen) | 0.473 | 0.0% / 34.7% | 3.30 |
| RLHFlow | GAP0-median | 0.812 | 0.0% / 34.7% | 5.68 |
| RLHFlow | GAP0-fixed | 0.814 | 0.0% / 34.7% | 5.71 |
| RLHFlow | ABS-fixed | 0.486 | 1.7% / 34.7% | 3.67 |

## 2. Flagging quality

PRMBench / Socratic / Hard2Verify: the official metric of `c4u_external_v1` (PRMBench PRMScore,
Socratic PRMScore form, Hard2Verify its official row), with TPR / FPR. ProcessBench: average F1 of the first flagged step.

### PRMBench

| method | Qwen-7B official (TPR/FPR) | Qwen-72B official (TPR/FPR) | PURE official (TPR/FPR) | RLHFlow official (TPR/FPR) |
|---|---|---|---|---|
| C4.U (frozen) | 71.44 (89/43) | 72.58 (89/41) | 69.94 (90/48) | 67.88 (90/54) |
| GAP0-median | 71.63 (89/43) | 72.53 (89/41) | 70.04 (90/50) | 67.75 (91/56) |
| GAP0-fixed | 68.73 (94/61) | 71.15 (94/56) | 67.73 (94/62) | 65.68 (88/56) |
| ABS-fixed | 68.05 (83/38) | 69.05 (80/27) | 68.88 (86/44) | 62.55 (77/42) |
| within-AUC of the rank | 0.840 / 0.840 / 0.842 / 0.837 | 0.853 / 0.852 / 0.852 / 0.853 | 0.818 / 0.819 / 0.815 / 0.811 | 0.790 / 0.788 / 0.763 / 0.768 |

### Socratic

| method | Qwen-7B official (TPR/FPR) | Qwen-72B official (TPR/FPR) | PURE official (TPR/FPR) | RLHFlow official (TPR/FPR) |
|---|---|---|---|---|
| C4.U (frozen) | 72.49 (84/39) | 67.25 (93/60) | 66.52 (89/58) | 53.87 (91/80) |
| GAP0-median | 72.57 (85/41) | 66.77 (93/61) | 66.22 (90/59) | 52.54 (94/83) |
| GAP0-fixed | 71.45 (90/50) | 55.21 (98/82) | 64.16 (95/67) | 34.94 (17/26) |
| ABS-fixed | 52.31 (32/6) | 67.76 (93/59) | 66.35 (91/60) | 37.78 (24/35) |
| within-AUC of the rank | 0.826 / 0.826 / 0.824 / 0.829 | 0.812 / 0.805 / 0.826 / 0.831 | 0.733 / 0.719 / 0.722 / 0.701 | 0.596 / 0.596 / 0.412 / 0.406 |

### Hard2Verify

| method | Qwen-7B official (TPR/FPR) | Qwen-72B official (TPR/FPR) | PURE official (TPR/FPR) | RLHFlow official (TPR/FPR) |
|---|---|---|---|---|
| C4.U (frozen) | 37.79 (87/76) | 34.61 (86/78) | 35.96 (83/77) | 21.96 (13/17) |
| GAP0-median | 37.17 (86/76) | 33.76 (87/79) | 33.98 (85/79) | 20.51 (12/20) |
| GAP0-fixed | 14.10 (96/92) | 19.91 (94/89) | 26.47 (90/84) | 23.45 (14/20) |
| ABS-fixed | 36.87 (83/76) | 29.64 (87/82) | 35.35 (84/78) | 47.73 (44/48) |
| within-AUC of the rank | 0.610 / 0.593 / 0.622 / 0.587 | 0.559 / 0.558 / 0.576 / 0.584 | 0.502 / 0.504 / 0.509 / 0.521 | 0.478 / 0.363 / 0.439 / 0.471 |

### ProcessBench

| method | Qwen-7B F1 (err / corr acc) | Qwen-72B F1 (err / corr acc) | PURE F1 (err / corr acc) | RLHFlow F1 (err / corr acc) |
|---|---|---|---|---|
| C4.U (frozen) | 1.3 (57 / 1) | 0.9 (62 / 0) | 0.5 (34 / 0) | 0.0 (17 / 0) |
| GAP0-median | 49.9 (58 / 44) | 45.1 (63 / 36) | 8.1 (37 / 5) | 0.0 (14 / 0) |
| GAP0-fixed | 63.5 (50 / 86) | 65.9 (53 / 86) | 44.2 (45 / 46) | 0.0 (14 / 0) |
| ABS-fixed | 66.1 (54 / 85) | 74.0 (68 / 81) | 33.6 (35 / 33) | 6.2 (16 / 4) |
| PRM native | 72.9 (62 / 89) | 78.2 (71 / 87) | 52.6 (39 / 84) | 29.2 (19 / 64) |
| GSP, PRM gate + count | 69.7 (57 / 89) | 75.6 (67 / 87) | 42.6 (29 / 84) | 29.8 (20 / 64) |
| (readout: first step with posterior > .5) | 54.0 / 54.4 / 65.0 | 58.2 / 49.5 / 75.0 | 15.3 / 44.6 / 39.6 | 0.0 / 0.0 / 6.0 |

## 3. ProcessBench paired bootstrap (1,000 draws, question-clustered, subset-stratified), average F1

| PRM | contrast | delta | 95% CI |
|---|---|---|---|
| Qwen-7B | GAP0-median - PRM native | -23.1 | [-25.4, -20.8] |
| Qwen-7B | GAP0-fixed - PRM native | -9.4 | [-11.0, -7.8] |
| Qwen-7B | ABS-fixed - PRM native | -6.8 | [-8.3, -5.3] |
| Qwen-7B | GAP0-median - GSP, PRM gate + count | -19.8 | [-22.1, -17.5] |
| Qwen-7B | GAP0-fixed - GSP, PRM gate + count | -6.1 | [-7.8, -4.5] |
| Qwen-7B | ABS-fixed - GSP, PRM gate + count | -3.5 | [-5.1, -2.0] |
| Qwen-72B | GAP0-median - PRM native | -33.1 | [-35.6, -30.8] |
| Qwen-72B | GAP0-fixed - PRM native | -12.3 | [-13.9, -10.5] |
| Qwen-72B | ABS-fixed - PRM native | -4.2 | [-5.3, -3.1] |
| Qwen-72B | GAP0-median - GSP, PRM gate + count | -30.5 | [-33.1, -28.2] |
| Qwen-72B | GAP0-fixed - GSP, PRM gate + count | -9.7 | [-11.4, -8.0] |
| Qwen-72B | ABS-fixed - GSP, PRM gate + count | -1.6 | [-2.7, -0.5] |
| PURE | GAP0-median - PRM native | -44.5 | [-47.3, -41.6] |
| PURE | GAP0-fixed - PRM native | -8.4 | [-11.0, -5.7] |
| PURE | ABS-fixed - PRM native | -19.0 | [-21.6, -16.3] |
| PURE | GAP0-median - GSP, PRM gate + count | -34.5 | [-37.5, -31.5] |
| PURE | GAP0-fixed - GSP, PRM gate + count | +1.6 | [-1.3, +4.8] |
| PURE | ABS-fixed - GSP, PRM gate + count | -9.0 | [-11.6, -6.1] |
| RLHFlow | GAP0-median - PRM native | -29.2 | [-31.4, -26.6] |
| RLHFlow | GAP0-fixed - PRM native | -29.2 | [-31.4, -26.6] |
| RLHFlow | ABS-fixed - PRM native | -23.0 | [-25.8, -20.4] |
| RLHFlow | GAP0-median - GSP, PRM gate + count | -29.8 | [-32.2, -27.5] |
| RLHFlow | GAP0-fixed - GSP, PRM gate + count | -29.8 | [-32.2, -27.5] |
| RLHFlow | ABS-fixed - GSP, PRM gate + count | -23.6 | [-26.4, -20.9] |

## 4. Fixed point

| cell | GAP0-fixed iterations (converged) | ABS-fixed iterations (converged) |
|---|---|---|
| prmbench|qwen_prm_7b | 9 (True) | 15 (True) |
| prmbench|qwen_prm_72b | 100 (False) | 9 (True) |
| prmbench|pure_prm | 100 (False) | 13 (True) |
| prmbench|rlhflow_prm | 4 (True) | 100 (False) |
| socratic|qwen_prm_7b | 100 (False) | 100 (False) |
| socratic|qwen_prm_72b | 100 (False) | 100 (False) |
| socratic|pure_prm | 9 (True) | 100 (False) |
| socratic|rlhflow_prm | 100 (False) | 100 (False) |
| hard2verify|qwen_prm_7b | 100 (False) | 100 (False) |
| hard2verify|qwen_prm_72b | 100 (False) | 100 (False) |
| hard2verify|pure_prm | 100 (False) | 100 (False) |
| hard2verify|rlhflow_prm | 3 (True) | 100 (False) |
| processbench|qwen_prm_7b | 12 (True) | 13 (True) |
| processbench|qwen_prm_72b | 100 (False) | 6 (True) |
| processbench|pure_prm | 9 (True) | 13 (True) |
| processbench|rlhflow_prm | 100 (False) | 3 (True) |
