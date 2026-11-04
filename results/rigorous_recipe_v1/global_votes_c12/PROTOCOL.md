# Protocol: global-threshold votes and an answer-level count (C12, Step 503), written before the real-data run

Approved by Omri 2026-11-04 ("כן, תתחיל"): replace the per-answer GAP quota in the vote layer, add an answer-level
error rate to the count. Base: C10 (adopted carry). Every fit is inside one PRM x benchmark cell, label-free.

## Correction recorded before running

In the chat I said an answer-level rate pi_a might "absorb the common factor" and flatten the threshold curve. That is
wrong for the pooled estimate: inside one step the group votes stay conditionally independent given y even when pi_a
varies across answers, so the pooled spectral fit still estimates psi, eta and the mean prevalence pi-bar without bias
(checked in `test_answer_prev.py`). pi_a changes only how the errors are split across answers (the per-answer count).
So the threshold curve tests the vote layer and representation, and the per-answer count is tested separately.

## Arms (one change each, ladder)

| arm | change vs the row above | what it isolates |
|---|---|---|
| C10_0 | reference, reproduced bit for bit from `orientation_c10` | |
| A1 | votes: GAP -> one global per-cell threshold, x_j > quantile_q(x_j), on the SAME C10-oriented continuous columns (answer-z). Raw PRM keeps p > .5. Flat count k = round(sum posterior). | removing the quota (per-answer flag counts become free) |
| A2 | count: answer-level prevalence, y ~ Bern(pi_a), pi_a ~ Beta(kappa pi-bar, kappa (1 - pi-bar)); k_a = round(E[m_a given the answer's votes]) | splitting errors across answers |
| A3 (PRMBench only) | votes of the 16 telemetry channels on their GLOBAL values (bundle `X34[:,18:34]`, global rank->normal, no per-answer z), same C10 signs; zp keeps its answer-z vote | per-answer z in the vote input (Socratic has no global channels yet) |
| A3flat | A3 with the flat count | A3 minus A1 at matched count rule |

Unchanged in every arm: L-SML score s, partition, C10 orientation, two-member groups, majority with AND tie, the
continuous ranking sum_k w_k xbar_k (only w_k = (logit psi_k + logit eta_k)/2 change, through the new fit), top-k, min k = 0.

## Estimators

- psi, eta, pi-bar: `spectral_binary` on group votes (Jaffe 2015), anchor = PRM group, as in C10.
- kappa by moments (no EM): rho = Var(pi_a) / (pi-bar (1 - pi-bar)) = <C_cross, u u^T> / <u u^T, u u^T>, where u u^T is
  the off-diagonal rank-one fit of the within-step vote covariance and C_cross the covariance of group votes of two
  different steps of the same answer at lag >= 3 (lags 1-2 excluded to keep Markov dependence out). kappa = 1/rho - 1;
  rho <= 0 means no detectable answer heterogeneity, kappa = inf, and A2 = A1 (declared). Pair-weighted, declared.
- E[m_a | V]: exact, Poisson-binomial of the flat posteriors reweighted by w(m) = BetaBin(m) / Bin(m; pi-bar).
  kappa -> inf gives sum of flat posteriors exactly (tested).

## Threshold q: fixed rule, decided now

Grid q in {.5, .6, .7, .75, .8, .85, .9}; the label-free curve is pi-bar(q), per cell and per vote input (A1/A2 share it;
A3 has its own). A flat region is a run of >= 3 consecutive grid points whose pi-bar range is <= .03. If one exists,
take the longest (tie: smallest range) and use its middle grid point (even length: the lower middle). If none exists in
a cell, that arm has NO q in that cell: no selected-q result is reported for it, and the stage stops for Omri's
decision (as promised in the chat). PRMScore at every q is stored only as a labelled diagnostic, never used to pick q.

## Outputs

Per cell: pi-bar(q), rho(q), flags per step; at the selected q, PRMScore with paired bootstrap (E.boot_weights, 2000,
Socratic by source problem) for A1/A2/A3/A3flat minus C10_0; within-AUC; flags per error; spearman(k, true count) and
mean |k - true count| (labelled diagnostics). Simulation checks in `test_answer_prev.py`.
