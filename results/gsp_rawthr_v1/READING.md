## 0. Reading

### 1. The information is there, mainly on ProcessBench

On ProcessBench the global (un-normalized) value separates the first error from earlier steps and from the steps of
correct answers much better than the answer-z value:

| feature | step AUC, answer-z | step AUC, global |
|---|---|---|
| PRM log-odds | .851 | .954 |
| q15_H1 | .723 | .855 |
| q15_VE1 | .724 | .870 |
| true_tail50 | .661 | .833 |
| logprob_margin | .716 | .822 |
| digit_spread | .718 | .823 |

On the other three benchmarks the difference is small:
- PRMBench and Socratic: +.00 to +.04 for most features, and some features are lower.
- Hard2Verify: mixed, everything near chance.

### 2. Per-feature thresholds fed to C4.U do not turn it into a consistent gain

| benchmark | frozen | answer-z inputs, label-free thresholds | label-calibrated thresholds (CV) |
|---|---|---|---|
| PRMBench | 71.44 | 67.69 | 64.48 |
| Socratic | 72.49 | 73.09 | 72.22 |
| Hard2Verify | 37.79 | 14.61 | 59.35 |
| ProcessBench | 1.3 | 65.1 | 52.2 |

- **ProcessBench.** The label-free version reaches 65.1. That is still below the PRM alone (72.9) and below GSP with
  the PRM's gate and count (69.7).
- **The large Hard2Verify gain.** It uses Hard2Verify's own labels to set the thresholds (5-fold CV, 177 answers).
- **Global vs answer-z inputs for the ranking.** This changes little. Within-answer AUC is .84 / .82 / .61-.69 in all
  arms.

### 3. Where it breaks: the count, not the ranking

C4.U's prevalence estimate follows the vote thresholds instead of the truth:
- **Label-free thresholds** flag as many steps as the PRM does. The estimate comes out below the truth: PRMBench .110
  vs .158, Hard2Verify .070 vs .401.
- **Balanced-accuracy thresholds** flag more steps. The estimate comes out above the truth: PRMBench .334 vs .158,
  Hard2Verify .537 vs .401.

If the votes were conditionally independent given the true label, the spectral estimate would not depend on where
each vote is cut. That it moves with the threshold points to dependence between the groups' votes as the estimation
problem. GAP and normalization are not that problem.

### 4. What this suggests

The global information is answer-level (does this answer contain an error, and roughly where). The ranking inside an
answer cannot use it by construction. Its natural place is an answer-level "error / no error" decision: a gate, or a
count. It does not belong in the step votes that drive the prevalence estimate.
