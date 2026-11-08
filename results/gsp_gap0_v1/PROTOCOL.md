# GAP that can flag nothing: protocol, written before any run (2026-11-08)

## The request

Omri, 2026-11-08, after Step 521: "the problem is that the original GAP always flags some step for every channel;
this is probably also the estimation problem on PRMBench. Try to solve it, and through it solve the whole flagging and
estimation problem."

## The diagnosis (label-free, Step 521 data)

GSP (frozen C4.U) builds a ±1 vote per column and step, then a vote per group, then a cross-group spectral fit (Jaffe
2015) that estimates the prevalence and a per-step error posterior. Its count is the sum of the posteriors.

GAP is relative to the answer. Per answer it flags the top k steps, with 1 ≤ k ≤ ceil(n/2). So every channel flags
at least one step in every answer, whether the answer has an error or not. GAP decides 17 of the 18 votes. The
exception is column 1, the raw PRM probability, which votes p > .5.

Each vote's rate is therefore fixed by answer lengths, not by errors. The spectral fit reads its prevalence from these
vote statistics, so the estimate inherits the forced rate:
- On ProcessBench no answer has every group voting "no error" on every step (0.0%, 4 PRMs).
- The count is 0 in at most 0.3% of answers, against 35% correct answers.
- The recipe's own F1 is 0.0-1.3.

## The fix: a step votes "error" only if it is also high on an absolute scale

Steps 1-7 of C4.U keep their arithmetic: L-SML partition and score, C4 orientation, Parisi |u| group weights,
cross-group spectral fit, naive-Bayes posterior, rank. The continuous columns stay as they are, so the ranking inputs
are unchanged. Only the ±1 votes change, and everything downstream of the votes follows from them: group votes, ψ, η,
prevalence, posterior, rank weights, count and flags.

**Absolute level per column.** It uses the same R1 data before its per-answer z-score.
- Columns 2-17: a_j = C4 sign × G_j, where G_j is the global rank→normal channel over the cell. Digit channels count
  only on their active steps.
- Column 0, the PRM: its absolute level is the PRM's own boundary, p > .5.
- Column 1 (p > .5) is unchanged.

**Three variants, all declared here before any run, all reported.**

| id | step vote of column j (j ≠ 1) | threshold τ_j |
|---|---|---|
| GAP0-median | GAP flag AND a_j > τ_j | the cell median of a_j (0 for a rank→normal channel); the PRM column: p > .5 |
| GAP0-fixed | GAP flag AND a_j > τ_j | the cell (1 − π̂) quantile of a_j; the PRM column: p > .5 |
| ABS-fixed | a_j > τ_j (no GAP) | the same fixed-point quantile; the PRM column: p > .5 |

- **The fixed point π̂.**
  - Start from C4.U's prevalence.
  - Set the thresholds, refit the spectral model and take the new prevalence.
  - Repeat until the change is below 1e-4, or for at most 100 iterations. Convergence is reported.

  π̂ is then the prevalence that the votes it defines reproduce: a self-consistent estimate that labels do not touch.
- **GAP0** keeps GAP's within-answer choice of candidate steps and only lets an answer have zero candidates.
- **ABS** drops the within-answer step entirely. It is the control: it shows whether GAP's relative choice still adds
  anything once an absolute floor exists.
- **The count** stays round(Σ posterior), with a minimum of 0. Flags are the top k steps by rank.
- **ProcessBench prediction:** the first flagged step. The first step with posterior > .5 is reported as a second
  readout.

**Code parity.** With the original GAP votes the new code must reproduce frozen C4.U's rank, posterior and flags
bitwise on every cell. Otherwise the run stops.

## Cells and measures

16 cells, one PRM each, nothing pooled across PRMs: PRMBench, Socratic, Hard2Verify and ProcessBench × Qwen-7B,
Qwen-72B, PURE and RLHFlow.

**Estimation, the question Omri asked.** Estimated vs true error rate.
- PRMBench, Socratic and Hard2Verify: the step prevalence π̂ vs the true share of erroneous steps, the mean flags per
  answer vs the mean true errors, and the zero-flag answers vs the truly error-free answers.
- ProcessBench, where only the first error is labelled: the share of answers with count 0 vs the share of correct
  answers.

**Flagging.**
- PRMBench, Socratic, Hard2Verify: official PRMScore, TPR, FPR and within-AUC, through the same `row_metrics` /
  `stats` as `c4u_external_v1` (parity: frozen C4.U's numbers in `FIXED.json` are reproduced).
- ProcessBench: average F1 and the accuracy on erroneous and on correct answers, through the Step 521 evaluator.

  Reference rows: the PRM alone, and GSP with the PRM's gate and count (69.7 / 75.6 / 42.6 / 29.8).

## Rules

- **Label-free.** Labels are used only for scoring.
- **Development evidence.** All 16 cells were inspected before, so no result here is confirmation.
- **Recipe id.** Any variant that is adopted gets a new recipe id. Frozen C4.U is not changed.
- **No sweep.** If none of the three works, the next idea is a new discussion, not a grid.
