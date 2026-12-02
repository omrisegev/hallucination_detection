# Red team: corrected global score, Stage 2 test result (2026-12-02)

**The numbers are right. What is weakened is the claim that the step-position correction raises ProcessBench F1.**
Placebo versions of the same three columns raise it as well, and the gain is not significant two-sided.

Three independent agents ran these checks for Stage 3 of `PROTOCOL.md`.

- **What they read:** only raw per-response files (FROZEN_*.npz, gold, labels, split, step tables) and code. None read a
  result summary.
- **Inputs:** every hash they read matches `FREEZE.json`.
- **Outputs:** their scripts and outputs are in the session scratchpad (`redteam_A/`, `redteam_B/`, `redteam_C/`), not in
  the repo.
- **Placebo arms:** the placebo and channel-drop arms below were run on test as diagnostics. They are not candidates.

## Claim, verdict, evidence

| CLAIM | VERDICT | EVIDENCE (agent, number, n_checked/n_total, file) |
| --- | --- | --- |
| PB test F1 43.34 -> 44.83, +1.49 [-0.13, +3.18] | confirmed | **A** (own 62-line numpy script): +1.4895 [-0.1305, +3.1763] with the claimed scheme; [-0.197, +3.093] with 10,000 draws (seed 7); 1,705/1,705 answers; `FROZEN_processbench_test.npz` a024b5c6. **B:** the same; 1,705/1,705 answers, 12,994/12,994 steps, 1,419/1,419 groups. **C:** the same. |
| PRMBench test -0.10 [-0.28, +0.07], inside the -0.50 margin | confirmed | **A:** -0.1038 [-0.2804, +0.0687]; 3,470/3,470 answers; scored pool 3,092 answers and 41,232 steps (378 control answers excluded); `FROZEN_prmbench_test.npz` d0d80a4e. **C:** a label shuffle gives a null mean of -0.092, so the small loss comes from flag placement, not from the labels. |
| Flags and thresholds follow the frozen rules | confirmed | **A:** SynCal flags = GAP & (score > tau) on 12,994/12,994 PB and 46,610/46,610 PRMBench steps. The transferred thresholds re-derive exactly from k = 1,183 / 5,718, with no tie at the boundary. |
| No labels or test data enter fitting | confirmed | **B:** `run.py` `predict()` (L162-287) reads no label field. Position tables, RankGauss reference and L-SML weights are fitted on dev; test thresholds are label-free. Dev and test groups share 0 groups; PB whitespace-normalized question text overlaps on 0/1,419. |
| The gain is tied to the labels | confirmed | **C:** PB labels permuted within subset, 1,000 draws: null mean -0.66, sd 0.77. The observed +1.49 beats 99.6% of draws (p = 0.005); permuting within subset and length gives p = 0.008. |
| The gain is significant | weakened | **C:** group arm-swap permutation, 10,000 draws: two-sided p = 0.076, one-sided p = 0.037. Share of bootstrap draws <= 0: 0.036. **A:** the lower bound is -0.13 with 2,000 draws and -0.20 with 10,000. |
| The step-position correction causes the PB gain | weakened | **C**, PB test (dev in parentheses): real table +1.49 (+2.24); zero table, answer-z only, +0.66 (+0.77); 20 permuted tables, median +0.57 (+0.68), 4/20 >= real on test, all keeping bucket 0 in place (0/20 on dev); the three columns replaced by noise, +0.31 to +1.87 (+1.27 to +2.31), with 3/5 seeds >= +1.49 on test. The large gains coincide with a re-weighting of other channels in the global head. `dominant_freq16` drops from 0.18 (SynCal) to 0.03 (real table and noise seed 0) but stays at 0.21 with the zero table. The digit channels rise from 0.23 to 0.36-0.41. The L-SML partition goes from 6 groups to 4. |
| The correction keeps useful information on PRMBench | confirmed | **C:** on test the real table is above 20/20 permuted tables. Noise gives -0.53 to -1.67, and dropping the three columns gives -0.87 [-1.12, -0.62]. |
| The PB gain is broad | weakened | **B:** by subset, gsm8k +3.37, math -0.76, olympiadbench +1.06, omnimath +2.28. gsm8k (199 answers) carries 57% of the +1.49; without it the gain is +0.86 [-0.71, +2.51]. Both test halves are positive: +1.24 and +1.52. |
| L-SML beats the simple mean | confirmed on PB; weakened on PRMBench | **C:** arm-swap p = 0.008 (PB) and < 1e-4 (PRMBench). 0.21 of the PRMBench +0.90 survives a label shuffle, because the mean arm places 421 vs 342 flags on 'correct' control answers. **B:** matched inside the official pool the PRMBench gap is +0.80; PB is positive in all four subsets. |

## Overall verdict: weakened

All three agents reproduce the numbers, and the ProcessBench gain is tied to the labels. But it is not significant
two-sided (p = 0.076), and it is not specific to the position correction. Replacing the same three columns with noise
does about as well on ProcessBench. The likely lever is the global head's channel weights. L-SML's group detection
changes them discretely whenever these columns change (`spectral_utils/fusion_utils.py` from line 1197, per agent C).
On PRMBench the correction does carry information.

## Test-side diagnostics, never candidates

- Dropping `dominant_freq16` from the uncorrected global head: dev +0.04, test +1.07 [+0.01, +2.15] (C).
- Dropping `chosen_surprisal`: test +1.13; the real table minus that arm is +0.36 [-1.14, +1.97] (C).
- The original score under the count-matched threshold rule, instead of the fixed tau: test +0.13 [-0.13, +0.62] (C).
  This small part of the gain comes from the rule, not from the score.

## Minor

- Seven test problems (9 answers, 7 groups) also appear in dev with different LaTeX formatting. Without them the delta is
  +1.4929 (B).
- PRMBench's k is matched over all steps, control answers included, as pre-declared. Matched inside the official pool
  instead, the delta is -0.107 (B, C).
- 81 PRMBench error-step annotations in 53 answers point past the last step and are ignored, as the archived loader
  does (A, B).
- The answer-z correction removes each answer's level and scale from the three columns. For `chosen_surprisal`, the
  between-answer variance share falls from 0.52 to 0.02 on PB. The answer maximum of the corrected score correlates more
  with length: Spearman 0.08 -> 0.26 (C).
