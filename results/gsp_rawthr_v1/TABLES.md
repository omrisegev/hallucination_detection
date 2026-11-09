# Per-feature thresholds on un-normalized data, fed to C4.U (Qwen-PRM-7B only, 2026-11-09)

Development evidence, one PRM: a feel for the idea, not a selection. Script `run.py`; numbers `RESULTS.json`.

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

## 1. Results per benchmark

| benchmark | arm | metric | TPR / FPR or err / corr acc | prevalence est / true | flags / true errors | no-flag / error-free |
|---|---|---|---|---|---|---|
| PRMBench | frozen C4.U (answer-z inputs, GAP votes) | 71.44 | 88.6 / 42.5 | 0.181 / 0.158 | 2.23 / 1.89 | 11.1% / 13.4% |
| PRMBench | answer-z inputs, label-free per-feature thresholds | 67.69 | 93.3 / 61.4 | 0.110 / 0.158 | 1.40 / 1.89 | 26.3% / 13.4% |
| PRMBench | global inputs, label-free per-feature thresholds | 67.77 | 93.3 / 61.3 | 0.110 / 0.158 | 1.40 / 1.89 | 26.3% / 13.4% |
| PRMBench | answer-z inputs, label-calibrated thresholds (CV) | 64.48 | 72.2 / 23.4 | 0.334 / 0.158 | 4.24 / 1.89 | 13.9% / 13.4% |
| PRMBench | global inputs, label-calibrated thresholds (CV) | 64.63 | 72.3 / 23.1 | 0.334 / 0.158 | 4.24 / 1.89 | 13.9% / 13.4% |
| Socratic | frozen C4.U (answer-z inputs, GAP votes) | 72.49 | 83.5 / 39.3 | 0.316 / 0.343 | 2.75 / 2.98 | 0.0% / 0.2% |
| Socratic | answer-z inputs, label-free per-feature thresholds | 73.09 | 86.0 / 41.2 | 0.292 / 0.343 | 2.55 / 2.98 | 4.5% / 0.2% |
| Socratic | global inputs, label-free per-feature thresholds | 66.79 | 92.0 / 60.3 | 0.232 / 0.343 | 1.64 / 2.98 | 32.9% / 0.2% |
| Socratic | answer-z inputs, label-calibrated thresholds (CV) | 72.22 | 70.0 / 20.6 | 0.473 / 0.343 | 4.08 / 2.98 | 2.0% / 0.2% |
| Socratic | global inputs, label-calibrated thresholds (CV) | 70.24 | 71.6 / 27.9 | 0.441 / 0.343 | 3.77 / 2.98 | 3.2% / 0.2% |
| Hard2Verify | frozen C4.U (answer-z inputs, GAP votes) | 37.79 | 86.8 / 75.8 | 0.176 / 0.401 | 1.69 / 3.86 | 1.1% / 23.2% |
| Hard2Verify | answer-z inputs, label-free per-feature thresholds | 14.61 | 96.2 / 92.1 | 0.070 / 0.401 | 0.53 / 3.86 | 65.5% / 23.2% |
| Hard2Verify | global inputs, label-free per-feature thresholds | 14.61 | 96.2 / 92.1 | 0.070 / 0.401 | 0.53 / 3.86 | 65.5% / 23.2% |
| Hard2Verify | answer-z inputs, label-calibrated thresholds (CV) | 59.35 | 54.8 / 35.3 | 0.537 / 0.401 | 5.10 / 3.86 | 2.3% / 23.2% |
| Hard2Verify | global inputs, label-calibrated thresholds (CV) | 59.66 | 54.7 / 34.4 | 0.541 / 0.401 | 5.14 / 3.86 | 2.3% / 23.2% |
| ProcessBench | frozen C4.U (answer-z inputs, GAP votes) | F1 1.3 | 56.7 / 0.7 | 0.271 / - | 2.04 / - | 0.3% / 34.7% |
| ProcessBench | answer-z inputs, label-free per-feature thresholds | F1 65.1 | 52.3 / 86.3 | 0.200 / - | 1.48 / - | 40.2% / 34.7% |
| ProcessBench | global inputs, label-free per-feature thresholds | F1 51.4 | 35.8 / 91.8 | 0.155 / - | 1.25 / - | 53.0% / 34.7% |
| ProcessBench | answer-z inputs, label-calibrated thresholds (CV) | F1 52.2 | 48.3 / 57.0 | 0.406 / - | 3.11 / - | 21.3% / 34.7% |
| ProcessBench | global inputs, label-calibrated thresholds (CV) | F1 55.2 | 49.7 / 62.3 | 0.401 / - | 2.92 / - | 24.6% / 34.7% |
| ProcessBench | PRM native | F1 72.9 | 61.9 / 89.0 |  | nan / - |  |
| ProcessBench | GSP, PRM gate + count | F1 69.7 | 57.4 / 89.0 |  | nan / - |  |

## 2. Information per feature: within-answer z vs global value (labels used, descriptive)

Direction-free AUC on the labelled steps (ProcessBench: the first error against the steps before it, plus all steps
of correct answers). The answer-level AUC (does the answer contain an error, from the answer's max or min) is
confounded by answer length, since longer answers contain more errors and have larger maxima; read it with care.

### PRMBench

| feature | step AUC answer-z | step AUC global | answer AUC answer-z | answer AUC global |
|---|---|---|---|---|
| PRM log-odds | 0.759 | 0.798 | 0.905 | 0.905 |
| PRM prob | 0.798 | 0.798 | 0.905 | 0.905 |
| q15_H1 | 0.735 | 0.753 | 0.625 | 0.784 |
| q15_VE1 | 0.743 | 0.735 | 0.534 | 0.685 |
| chosen_surprisal | 0.710 | 0.745 | 0.566 | 0.776 |
| logprob_margin | 0.709 | 0.726 | 0.617 | 0.597 |
| true_tail50 | 0.743 | 0.741 | 0.600 | 0.794 |
| energy_level | 0.761 | 0.742 | 0.533 | 0.613 |
| energy_innovation | 0.601 | 0.603 | 0.584 | 0.852 |
| top15_turnover | 0.568 | 0.569 | 0.705 | 0.849 |
| top50_js | 0.589 | 0.584 | 0.540 | 0.912 |
| dominant_freq16 | 0.573 | 0.578 | 0.546 | 0.513 |
| bocpd_p0 | 0.609 | 0.587 | 0.604 | 0.800 |
| realized_z | 0.541 | 0.541 | 0.586 | 0.592 |
| realized_drv | 0.696 | 0.726 | 0.634 | 0.724 |
| digit_alternative | 0.691 | 0.681 | 0.768 | 0.816 |
| digit_spread | 0.712 | 0.695 | 0.748 | 0.825 |
| digit_alternative_innovation | 0.685 | 0.679 | 0.732 | 0.697 |

### Socratic

| feature | step AUC answer-z | step AUC global | answer AUC answer-z | answer AUC global |
|---|---|---|---|---|
| PRM log-odds | 0.789 | 0.820 | 0.778 | 0.828 |
| PRM prob | 0.820 | 0.820 | 0.828 | 0.828 |
| q15_H1 | 0.714 | 0.742 | 0.805 | 0.731 |
| q15_VE1 | 0.703 | 0.723 | 0.854 | 0.819 |
| chosen_surprisal | 0.681 | 0.707 | 0.905 | 0.816 |
| logprob_margin | 0.643 | 0.658 | 0.809 | 0.866 |
| true_tail50 | 0.760 | 0.780 | 0.812 | 0.905 |
| energy_level | 0.666 | 0.677 | 0.897 | 0.800 |
| energy_innovation | 0.646 | 0.670 | 0.825 | 0.902 |
| top15_turnover | 0.568 | 0.571 | 0.873 | 0.863 |
| top50_js | 0.665 | 0.685 | 0.869 | 0.827 |
| dominant_freq16 | 0.519 | 0.507 | 0.887 | 0.883 |
| bocpd_p0 | 0.543 | 0.513 | 0.846 | 0.920 |
| realized_z | 0.574 | 0.575 | 0.972 | 0.969 |
| realized_drv | 0.602 | 0.613 | 0.835 | 0.810 |
| digit_alternative | 0.681 | 0.681 | 0.831 | 0.784 |
| digit_spread | 0.704 | 0.703 | 0.873 | 0.777 |
| digit_alternative_innovation | 0.675 | 0.675 | 0.809 | 0.825 |

### Hard2Verify

| feature | step AUC answer-z | step AUC global | answer AUC answer-z | answer AUC global |
|---|---|---|---|---|
| PRM log-odds | 0.601 | 0.634 | 0.624 | 0.639 |
| PRM prob | 0.634 | 0.634 | 0.639 | 0.639 |
| q15_H1 | 0.593 | 0.586 | 0.565 | 0.557 |
| q15_VE1 | 0.603 | 0.601 | 0.575 | 0.585 |
| chosen_surprisal | 0.525 | 0.531 | 0.523 | 0.574 |
| logprob_margin | 0.562 | 0.552 | 0.596 | 0.556 |
| true_tail50 | 0.687 | 0.689 | 0.587 | 0.680 |
| energy_level | 0.550 | 0.533 | 0.570 | 0.565 |
| energy_innovation | 0.607 | 0.599 | 0.543 | 0.617 |
| top15_turnover | 0.547 | 0.517 | 0.537 | 0.510 |
| top50_js | 0.598 | 0.558 | 0.537 | 0.574 |
| dominant_freq16 | 0.517 | 0.525 | 0.562 | 0.538 |
| bocpd_p0 | 0.519 | 0.554 | 0.546 | 0.580 |
| realized_z | 0.570 | 0.571 | 0.541 | 0.549 |
| realized_drv | 0.536 | 0.521 | 0.553 | 0.594 |
| digit_alternative | 0.543 | 0.505 | 0.527 | 0.557 |
| digit_spread | 0.561 | 0.527 | 0.628 | 0.579 |
| digit_alternative_innovation | 0.537 | 0.500 | 0.528 | 0.553 |

### ProcessBench

| feature | step AUC answer-z | step AUC global | answer AUC answer-z | answer AUC global |
|---|---|---|---|---|
| PRM log-odds | 0.851 | 0.954 | 0.556 | 0.899 |
| PRM prob | 0.954 | 0.954 | 0.899 | 0.899 |
| q15_H1 | 0.723 | 0.855 | 0.727 | 0.832 |
| q15_VE1 | 0.724 | 0.870 | 0.744 | 0.822 |
| chosen_surprisal | 0.669 | 0.750 | 0.783 | 0.827 |
| logprob_margin | 0.716 | 0.822 | 0.791 | 0.858 |
| true_tail50 | 0.661 | 0.833 | 0.846 | 0.722 |
| energy_level | 0.757 | 0.848 | 0.708 | 0.736 |
| energy_innovation | 0.525 | 0.567 | 0.814 | 0.628 |
| top15_turnover | 0.561 | 0.597 | 0.847 | 0.796 |
| top50_js | 0.509 | 0.570 | 0.913 | 0.595 |
| dominant_freq16 | 0.551 | 0.575 | 0.717 | 0.692 |
| bocpd_p0 | 0.649 | 0.636 | 0.758 | 0.700 |
| realized_z | 0.512 | 0.511 | 0.897 | 0.891 |
| realized_drv | 0.628 | 0.689 | 0.758 | 0.787 |
| digit_alternative | 0.714 | 0.801 | 0.782 | 0.674 |
| digit_spread | 0.718 | 0.823 | 0.791 | 0.708 |
| digit_alternative_innovation | 0.713 | 0.801 | 0.782 | 0.761 |

