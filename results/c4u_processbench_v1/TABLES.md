# GSP (frozen C4.U) on ProcessBench: first-error rules (2026-11-08)

Development evidence: ProcessBench was inspected before. One PRM per cell. Script `run.py`, numbers `RESULTS.json`,
gates `PARITY.json`. F1 = harmonic mean of accuracy on erroneous answers (exact first-error step) and on correct
answers ("no error"), per subset, then averaged over the 4 subsets. "err acc" and "corr acc" are the subset means.

## 0. Reading (development evidence, ProcessBench inspected before)

- **GSP's own count fails on ProcessBench.** It almost never says "no error" (count 0 in 0.0-0.3% of answers; accuracy
  on correct answers 0.0-0.7%), so its F1 is 0.0-1.3 although 35% of answers are correct. The posterior > .5 and
  prevalence-quantile thresholds on GSP's scores also rarely say "no error" (0-9% of answers; F1 0.2-30.7).
- **Best label-free rule for GSP: the PRM's gate and count, GSP's order (NC, the rule of the stored Oct 22 numbers).**
  69.7 / 75.6 / 42.6 / 29.8 vs the PRM alone 72.9 / 78.2 / 52.6 / 29.2: below it on 3 PRMs (-3.3, -2.6, -10.0, CIs
  exclude 0), tied on RLHFlow (+0.7 [-0.9, +2.4]). Above the Oct 22 fusion under the same rule on Qwen-7B (+2.5) and
  Qwen-72B (+6.8), tied on PURE, below on RLHFlow (-3.2). Correct-answer accuracy is identical (the gate is the
  PRM's), so the loss is in locating the first error: error-answer accuracy 57.4 / 67.1 / 28.7 / 19.5 vs the PRM's
  61.9 / 71.2 / 39.0 / 19.1.
- **Label-calibrated (one global threshold, grouped 5-fold CV)** does not rescue GSP: 52.3 / 56.9 / 33.7 / 25.8 vs the
  PRM with the same calibration 73.2 / 79.6 / 56.7 / 31.8. GSP's score is built mostly from within-answer z-scores, so a
  single cell-wide threshold separates answers poorly.
- **Side result:** the PRM thresholded at the quantile set by GSP's estimated prevalence is mixed against the PRM's own
  0.5 rule: PURE +3.4 [+1.4, +5.3], Qwen-7B -2.5 [-3.9, -1.1], Qwen-72B 0.0, RLHFlow +0.8 (n.s.).
- **Within-answer ranking:** GSP is level with the PRM on the Qwen PRMs (.936 vs .939, .956 vs .951) and far below on
  PURE (.737 vs .925); on RLHFlow both are below .5 (.448, PRM .329).

## 1. Average F1 per rule and PRM

| rule | access | Qwen-PRM-7B | Qwen-PRM-72B | PURE | RLHFlow |
|---|---|---|---|---|---|
| PRM: native (reward < .5) | label-free | 72.9 | 78.2 | 52.6 | 29.2 |
| Oct22: NC (PRM gate + count, Oct22 order) | label-free | 67.2 | 68.8 | 42.1 | 33.0 |
| GSP: own count (frozen flags) | label-free | 1.3 | 0.9 | 0.5 | 0.0 |
| GSP: NC (PRM gate + count, GSP order) | label-free | 69.7 | 75.6 | 42.6 | 29.8 |
| GSP: posterior > .5 | label-free | 15.7 | 24.9 | 8.4 | 0.2 |
| GSP: score > quantile(1 - GSP prevalence) | label-free | 19.6 | 30.7 | 10.0 | 0.9 |
| PRM: score > quantile(1 - GSP prevalence) | label-free | 70.5 | 78.2 | 55.9 | 30.0 |
| PRM: GSP count, PRM order | label-free | 1.3 | 0.9 | 0.5 | 0.0 |
| Oct22: score > quantile(1 - GSP prevalence) | label-free | 8.5 | 11.5 | 7.8 | 0.1 |
| Oct22: GSP count, Oct22 order | label-free | 1.3 | 0.9 | 0.5 | 0.0 |
| GSP: CV threshold (label-calibrated) | label-calibrated (grouped 5-fold CV) | 52.3 | 56.9 | 33.7 | 25.8 |
| PRM: CV threshold (label-calibrated) | label-calibrated (grouped 5-fold CV) | 73.2 | 79.6 | 56.7 | 31.8 |
| Oct22: CV threshold (label-calibrated) | label-calibrated (grouped 5-fold CV) | 38.4 | 40.4 | 31.7 | 25.5 |
| GSP posterior: CV threshold (label-calibrated) | label-calibrated (grouped 5-fold CV) | 50.0 | 61.2 | 27.2 | 28.8 |
| published PRM (ProcessBench paper / model card) | | 73.5 | 78.3 | 57.5 | 28.4 |

## 2. Accuracy on erroneous vs correct answers (subset means) and share predicted "no error"

| rule | Qwen-PRM-7B err / corr / no-err% | Qwen-PRM-72B err / corr / no-err% | PURE err / corr / no-err% | RLHFlow err / corr / no-err% |
|---|---|---|---|---|
| PRM: native (reward < .5) | 61.9 / 89.0 / 40 | 71.2 / 86.7 / 33 | 39.0 / 84.5 / 48 | 19.1 / 64.3 / 36 |
| Oct22: NC (PRM gate + count, Oct22 order) | 54.2 / 89.0 / 40 | 57.1 / 86.7 / 33 | 28.3 / 84.5 / 48 | 22.3 / 64.3 / 36 |
| GSP: own count (frozen flags) | 56.7 / 0.7 / 0 | 62.0 / 0.5 / 0 | 34.4 / 0.3 / 0 | 17.3 / 0.0 / 0 |
| GSP: NC (PRM gate + count, GSP order) | 57.4 / 89.0 / 40 | 67.1 / 86.7 / 33 | 28.7 / 84.5 / 48 | 19.5 / 64.3 / 36 |
| GSP: posterior > .5 | 55.5 / 9.4 / 6 | 54.8 / 16.5 / 9 | 29.0 / 5.1 / 5 | 17.3 / 0.1 / 0 |
| GSP: score > quantile(1 - GSP prevalence) | 58.7 / 12.1 / 5 | 65.4 / 20.2 / 8 | 35.1 / 5.9 / 5 | 19.8 / 0.5 / 0 |
| PRM: score > quantile(1 - GSP prevalence) | 64.4 / 77.9 / 30 | 71.3 / 86.5 / 33 | 49.8 / 64.3 / 30 | 23.8 / 40.9 / 15 |
| PRM: GSP count, PRM order | 61.5 / 0.7 / 0 | 68.2 / 0.5 / 0 | 44.4 / 0.3 / 0 | 22.0 / 0.0 / 0 |
| Oct22: score > quantile(1 - GSP prevalence) | 51.9 / 4.7 / 3 | 55.0 / 6.4 / 5 | 36.4 / 4.4 / 4 | 23.2 / 0.1 / 0 |
| Oct22: GSP count, Oct22 order | 54.9 / 0.7 / 0 | 56.8 / 0.5 / 0 | 34.3 / 0.3 / 0 | 19.4 / 0.0 / 0 |
| GSP: CV threshold (label-calibrated) | 43.4 / 66.5 / 39 | 50.0 / 66.6 / 35 | 27.0 / 45.8 / 44 | 18.8 / 41.4 / 30 |
| PRM: CV threshold (label-calibrated) | 63.0 / 87.5 / 38 | 70.6 / 91.3 / 37 | 47.9 / 70.4 / 34 | 23.2 / 51.1 / 23 |
| Oct22: CV threshold (label-calibrated) | 33.0 / 47.8 / 47 | 35.0 / 48.2 / 45 | 25.1 / 44.5 / 46 | 20.1 / 36.3 / 41 |
| GSP posterior: CV threshold (label-calibrated) | 34.8 / 92.5 / 60 | 46.8 / 88.9 / 46 | 23.0 / 39.0 / 45 | 21.3 / 44.9 / 33 |

Gold share of erroneous answers: Qwen-PRM-7B 65%, Qwen-PRM-72B 65%, PURE 65%, RLHFlow 65%

## 3. Per subset F1

### Qwen-PRM-7B

| rule | gsm8k | math | olympiadbench | omnimath | avg |
|---|---|---|---|---|---|
| PRM: native (reward < .5) | 81.8 | 77.2 | 66.7 | 66.1 | 72.9 |
| Oct22: NC (PRM gate + count, Oct22 order) | 78.1 | 70.4 | 61.4 | 59.0 | 67.2 |
| GSP: own count (frozen flags) | 1.0 | 1.5 | 1.2 | 1.6 | 1.3 |
| GSP: NC (PRM gate + count, GSP order) | 79.8 | 74.0 | 63.0 | 61.9 | 69.7 |
| GSP: posterior > .5 | 11.4 | 15.0 | 19.1 | 17.5 | 15.7 |
| GSP: score > quantile(1 - GSP prevalence) | 23.4 | 29.1 | 10.6 | 15.4 | 19.6 |
| PRM: score > quantile(1 - GSP prevalence) | 81.9 | 75.2 | 63.1 | 61.8 | 70.5 |
| PRM: GSP count, PRM order | 1.0 | 1.5 | 1.2 | 1.6 | 1.3 |
| Oct22: score > quantile(1 - GSP prevalence) | 10.5 | 13.3 | 3.4 | 6.9 | 8.5 |
| Oct22: GSP count, Oct22 order | 1.0 | 1.5 | 1.2 | 1.6 | 1.3 |
| GSP: CV threshold (label-calibrated) | 64.6 | 51.9 | 49.0 | 43.5 | 52.3 |
| PRM: CV threshold (label-calibrated) | 81.6 | 78.0 | 67.3 | 66.0 | 73.2 |
| Oct22: CV threshold (label-calibrated) | 48.8 | 37.3 | 35.9 | 31.7 | 38.4 |
| GSP posterior: CV threshold (label-calibrated) | 66.6 | 48.6 | 45.8 | 39.1 | 50.0 |

### Qwen-PRM-72B

| rule | gsm8k | math | olympiadbench | omnimath | avg |
|---|---|---|---|---|---|
| PRM: native (reward < .5) | 87.0 | 80.3 | 74.1 | 71.4 | 78.2 |
| Oct22: NC (PRM gate + count, Oct22 order) | 77.9 | 71.4 | 62.2 | 63.8 | 68.8 |
| GSP: own count (frozen flags) | 2.0 | 1.0 | 0.6 | 0.0 | 0.9 |
| GSP: NC (PRM gate + count, GSP order) | 84.9 | 77.5 | 71.1 | 69.0 | 75.6 |
| GSP: posterior > .5 | 17.0 | 29.1 | 26.7 | 26.8 | 24.9 |
| GSP: score > quantile(1 - GSP prevalence) | 39.3 | 34.5 | 22.2 | 26.8 | 30.7 |
| PRM: score > quantile(1 - GSP prevalence) | 87.0 | 80.4 | 74.1 | 71.2 | 78.2 |
| PRM: GSP count, PRM order | 2.0 | 1.0 | 0.6 | 0.0 | 0.9 |
| Oct22: score > quantile(1 - GSP prevalence) | 15.5 | 11.9 | 8.1 | 10.4 | 11.5 |
| Oct22: GSP count, Oct22 order | 2.0 | 1.0 | 0.6 | 0.0 | 0.9 |
| GSP: CV threshold (label-calibrated) | 67.2 | 57.0 | 52.6 | 50.7 | 56.9 |
| PRM: CV threshold (label-calibrated) | 86.3 | 82.3 | 76.6 | 73.2 | 79.6 |
| Oct22: CV threshold (label-calibrated) | 49.8 | 37.5 | 38.0 | 36.3 | 40.4 |
| GSP posterior: CV threshold (label-calibrated) | 72.8 | 58.7 | 58.7 | 54.7 | 61.2 |

### PURE

| rule | gsm8k | math | olympiadbench | omnimath | avg |
|---|---|---|---|---|---|
| PRM: native (reward < .5) | 63.3 | 62.9 | 45.3 | 38.7 | 52.6 |
| Oct22: NC (PRM gate + count, Oct22 order) | 46.0 | 49.9 | 36.8 | 35.6 | 42.1 |
| GSP: own count (frozen flags) | 0.0 | 0.5 | 0.0 | 1.6 | 0.5 |
| GSP: NC (PRM gate + count, GSP order) | 47.0 | 50.2 | 36.7 | 36.5 | 42.6 |
| GSP: posterior > .5 | 7.5 | 5.4 | 8.7 | 11.9 | 8.4 |
| GSP: score > quantile(1 - GSP prevalence) | 12.5 | 13.0 | 8.4 | 6.0 | 10.0 |
| PRM: score > quantile(1 - GSP prevalence) | 66.2 | 62.1 | 49.9 | 45.5 | 55.9 |
| PRM: GSP count, PRM order | 0.0 | 0.5 | 0.0 | 1.6 | 0.5 |
| Oct22: score > quantile(1 - GSP prevalence) | 8.5 | 10.6 | 6.3 | 6.0 | 7.8 |
| Oct22: GSP count, Oct22 order | 0.0 | 0.5 | 0.0 | 1.6 | 0.5 |
| GSP: CV threshold (label-calibrated) | 42.0 | 34.2 | 29.2 | 29.3 | 33.7 |
| PRM: CV threshold (label-calibrated) | 67.7 | 63.2 | 50.6 | 45.5 | 56.7 |
| Oct22: CV threshold (label-calibrated) | 39.0 | 32.3 | 27.5 | 27.9 | 31.7 |
| GSP posterior: CV threshold (label-calibrated) | 33.0 | 29.8 | 23.7 | 22.2 | 27.2 |

### RLHFlow

| rule | gsm8k | math | olympiadbench | omnimath | avg |
|---|---|---|---|---|---|
| PRM: native (reward < .5) | 51.9 | 34.4 | 14.3 | 16.1 | 29.2 |
| Oct22: NC (PRM gate + count, Oct22 order) | 44.2 | 38.2 | 24.0 | 25.9 | 33.0 |
| GSP: own count (frozen flags) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| GSP: NC (PRM gate + count, GSP order) | 48.7 | 35.4 | 16.3 | 19.0 | 29.8 |
| GSP: posterior > .5 | 0.0 | 0.0 | 0.0 | 0.8 | 0.2 |
| GSP: score > quantile(1 - GSP prevalence) | 3.0 | 0.5 | 0.0 | 0.0 | 0.9 |
| PRM: score > quantile(1 - GSP prevalence) | 61.3 | 32.6 | 10.7 | 15.2 | 30.0 |
| PRM: GSP count, PRM order | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Oct22: score > quantile(1 - GSP prevalence) | 0.0 | 0.5 | 0.0 | 0.0 | 0.1 |
| Oct22: GSP count, Oct22 order | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| GSP: CV threshold (label-calibrated) | 44.6 | 28.6 | 13.9 | 16.2 | 25.8 |
| PRM: CV threshold (label-calibrated) | 60.7 | 36.5 | 13.9 | 15.9 | 31.8 |
| Oct22: CV threshold (label-calibrated) | 40.6 | 23.5 | 19.2 | 18.6 | 25.5 |
| GSP posterior: CV threshold (label-calibrated) | 45.9 | 30.0 | 20.2 | 18.8 | 28.8 |

## 4. Paired bootstrap (1,000 draws, question-clustered, subset-stratified): average F1 difference

| PRM | contrast | delta | 95% CI |
|---|---|---|---|
| Qwen-PRM-7B | GSP: own count (frozen flags) - PRM: native (reward < .5) | -71.6 | [-73.4, -69.6] |
| Qwen-PRM-7B | GSP: NC (PRM gate + count, GSP order) - PRM: native (reward < .5) | -3.3 | [-4.2, -2.3] |
| Qwen-PRM-7B | GSP: posterior > .5 - PRM: native (reward < .5) | -57.2 | [-60.2, -54.3] |
| Qwen-PRM-7B | GSP: score > quantile(1 - GSP prevalence) - PRM: native (reward < .5) | -53.3 | [-56.2, -50.4] |
| Qwen-PRM-7B | PRM: score > quantile(1 - GSP prevalence) - PRM: native (reward < .5) | -2.5 | [-3.9, -1.1] |
| Qwen-PRM-7B | GSP: NC (PRM gate + count, GSP order) - Oct22: NC (PRM gate + count, Oct22 order) | +2.5 | [+1.5, +3.5] |
| Qwen-PRM-7B | GSP: CV threshold (label-calibrated) - PRM: CV threshold (label-calibrated) | -21.0 | [-23.0, -18.9] |
| Qwen-PRM-72B | GSP: own count (frozen flags) - PRM: native (reward < .5) | -77.3 | [-79.0, -75.6] |
| Qwen-PRM-72B | GSP: NC (PRM gate + count, GSP order) - PRM: native (reward < .5) | -2.6 | [-3.4, -1.8] |
| Qwen-PRM-72B | GSP: posterior > .5 - PRM: native (reward < .5) | -53.3 | [-56.1, -50.7] |
| Qwen-PRM-72B | GSP: score > quantile(1 - GSP prevalence) - PRM: native (reward < .5) | -47.5 | [-50.6, -44.7] |
| Qwen-PRM-72B | PRM: score > quantile(1 - GSP prevalence) - PRM: native (reward < .5) | -0.0 | [-0.2, +0.1] |
| Qwen-PRM-72B | GSP: NC (PRM gate + count, GSP order) - Oct22: NC (PRM gate + count, Oct22 order) | +6.8 | [+5.7, +8.0] |
| Qwen-PRM-72B | GSP: CV threshold (label-calibrated) - PRM: CV threshold (label-calibrated) | -22.8 | [-24.7, -20.8] |
| PURE | GSP: own count (frozen flags) - PRM: native (reward < .5) | -52.0 | [-54.1, -49.8] |
| PURE | GSP: NC (PRM gate + count, GSP order) - PRM: native (reward < .5) | -10.0 | [-12.7, -7.4] |
| PURE | GSP: posterior > .5 - PRM: native (reward < .5) | -44.2 | [-46.9, -41.4] |
| PURE | GSP: score > quantile(1 - GSP prevalence) - PRM: native (reward < .5) | -42.6 | [-45.5, -39.9] |
| PURE | PRM: score > quantile(1 - GSP prevalence) - PRM: native (reward < .5) | +3.4 | [+1.4, +5.3] |
| PURE | GSP: NC (PRM gate + count, GSP order) - Oct22: NC (PRM gate + count, Oct22 order) | +0.5 | [-0.4, +1.5] |
| PURE | GSP: CV threshold (label-calibrated) - PRM: CV threshold (label-calibrated) | -23.1 | [-25.6, -20.7] |
| RLHFlow | GSP: own count (frozen flags) - PRM: native (reward < .5) | -29.2 | [-31.4, -26.6] |
| RLHFlow | GSP: NC (PRM gate + count, GSP order) - PRM: native (reward < .5) | +0.7 | [-0.9, +2.4] |
| RLHFlow | GSP: posterior > .5 - PRM: native (reward < .5) | -29.0 | [-31.3, -26.4] |
| RLHFlow | GSP: score > quantile(1 - GSP prevalence) - PRM: native (reward < .5) | -28.3 | [-30.7, -25.7] |
| RLHFlow | PRM: score > quantile(1 - GSP prevalence) - PRM: native (reward < .5) | +0.8 | [-1.1, +2.9] |
| RLHFlow | GSP: NC (PRM gate + count, GSP order) - Oct22: NC (PRM gate + count, Oct22 order) | -3.2 | [-4.7, -1.5] |
| RLHFlow | GSP: CV threshold (label-calibrated) - PRM: CV threshold (label-calibrated) | -5.9 | [-7.8, -3.9] |

## 5. GSP fit and ranking quality

| PRM | groups | estimated step prevalence | mean count | answers with count 0 | steps with posterior > .5 | within-AUC GSP / PRM / Oct22 |
|---|---|---|---|---|---|---|
| Qwen-PRM-7B | 5 | 0.271 | 2.04 | 0.3% | 22.9% | 0.936 / 0.939 / 0.910 |
| Qwen-PRM-72B | 4 | 0.248 | 1.86 | 0.2% | 20.0% | 0.956 / 0.951 / 0.920 |
| PURE | 5 | 0.254 | 1.91 | 0.1% | 22.9% | 0.737 / 0.925 / 0.728 |
| RLHFlow | 5 | 0.473 | 3.30 | 0.0% | 31.4% | 0.448 / 0.329 / 0.558 |

Within-AUC: per erroneous answer with first error at step >= 1, AUC of the first-error step against the steps
before it, averaged (pb_metrics.within_auc_per_answer).

Gates: 84 of 84 pass (`PARITY.json`).
