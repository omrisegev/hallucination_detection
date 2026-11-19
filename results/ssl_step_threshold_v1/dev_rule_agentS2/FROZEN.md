# agentS2 frozen rules (written 2026-11-19 22:19 IST, before any gold label of these rules was read)

Labels read so far: only the parity gate of the brief (`parity.py`, reference rules only: PASS). No label was used in
`pseudo.py` (it never touches Cd.lab / err / y_ans / wrong_step / clean_step / keep / cls), and no labelled number of
the rules below has been computed.

## Self-supervision signal: a matched-prefix pseudo-benchmark

For every dev V3 child (last number of step k edited by +-1) and every dev V4 child (step k replaced by another
answer's step to the same question), with local error step k >= 1:
- pseudo-clean = the PARENT's steps 0..k (real text, length k+1);
- pseudo-wrong = the CHILD's steps 0..k (identical up to k-1; step k corrupted; pseudo first error = k).
Pairs are length-matched, so length cannot separate them. realized_z (channel 11, a per-answer z of the full answer)
is re-standardised inside each prefix (other channels of a child prefix equal the parent's exactly before k; checked).
Scoring = the frozen method-of-record pipeline fitted on the real dev pool (load_dev): R0 per-answer z, the L-SML
linear map W (s = X @ W reproduces s0 on the real pool), GAP flags, answer score sA = AnswerModel.score(feats, M = 1),
and the global step score sg = RankGauss(dev pool) @ Wg (orientation + by label-free corr with s0: +.63 PB / +.84 PRMB).
Pseudo-metric: PB style = average over the 4 subsets (from the uid prefix) of HM(exact first-error hit on pseudo-wrong,
0 flags on pseudo-clean); PRMBench style = PRMScore with error step = k of each pseudo-wrong, all pseudo steps kept.
Contamination is known and accepted: real parents are mostly wrong, so a pseudo-clean prefix contains a real error
whenever the parent's first error is <= k, and a V4 child may remove the parent's error at k.

## Rules (3 variants, all applied to the real dev answers by `pseudo.py`, outputs `out/RULES_<bench>.npz`)

Strata = real-dev #steps quintile edges (np.quantile(n, [.2,.4,.6,.8]), searchsorted 'left'); a pseudo answer is placed
by its own length. alpha / beta grid 0, .01, ..., 1. Ties of the pseudo-metric -> the LARGEST alpha/beta (more open).

- **A (answer gate, all pairs).** t_s = (1 - alpha) quantile of pseudo-clean sA in stratum s (fewer than 30
  pseudo-clean answers -> pool downward strata until >= 30; alpha = 1 -> -inf, alpha = 0 -> max). Real answer opens iff
  sC > t_stratum(n); GAP flags (f0) only on open answers, else 0 flags. alpha chosen by max pseudo-metric.
  Result: PB alpha .62 (real open share .674); PRMB alpha .68 (real open .829).
- **B (answer gate, filtered pairs).** As A, but only pairs whose parent's first GAP flag (full real answer, f0) is
  AFTER k (the prefix ends before the region the pipeline itself suspects). PB 372 pairs, PRMB 2,540.
  Result: PB alpha .62 (real open .821); PRMB alpha .44 (real open .837).
- **C (step gate, all pairs).** Keep a GAP flag only where sg > tau; tau = (1 - beta) quantile of sg over the GAP-flagged
  pseudo-clean steps (global, absolute). An answer with no surviving flag has 0 flags. beta by max pseudo-metric.
  Result: PB beta .51, tau 1.402 (real 0-flag share .326, keeps 57.7% of flags); PRMB beta .46, tau 2.035 (0-flag
  .176, keeps 66.8% of flags).

## Evaluation (pre-declared, `eval.py`)

Per benchmark, all three variants: PB F1 and SLA, PRMBench PRMScore, 0-flag share, paired differences with 95%
group-bootstrap CI (load_dev draws, 2,000) vs (i) no gate (f0), (ii) label-free pi-hat sC gate (.580 PB / .704 PRMB),
(iii) label-free pi-hat length-neutral d2 gate (agentX1 LN_SCORES). No variant is declared primary; all three are
reported. Post-evaluation, clearly marked label-based diagnostics: real-data metric curve over alpha/beta (synthetic
vs real optimum), pseudo-clean contamination rate, real vs pseudo GAP hit rate. The rules are not changed after this.

Hashes (sha256): pseudo.py 25a90edf...a64c; out/RULES_processbench.npz 4934635...1d4f; out/RULES_prmbench.npz
3347557c...8e32258; out/PSEUDO_LABELFREE.json 8dd64377...2d62.
