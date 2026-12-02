# Head-2 partition stability (L-SML group detection), dev only. 2026-12-02

**Question.** Is the global head's (head 2) L-SML partition fragile, so that almost any change to a few columns
flips it and moves PB F1 by 1-2 points? Do the corrected-global +2.24 dev gain and the placebo gains fall inside
the original head 2's own fit-to-fit variation?

**Answer.** On ProcessBench the partition is fragile: SynCal's K=6 wins by a relative residual margin of 1.5e-4
(0.04 bootstrap sd). Only 18% of 400 question-group bootstrap refits keep it, and tiny noise flips it. But the
flips move PB dev F1 only within 42.77-44.11 (sd 0.29). **0/400 bootstrap refits and 0/500 perturbation refits
reach 44.9, let alone 45.87.**

On the same 200 resamples, the real-table arm and the noise placebo beat the original in 200/200 draws, with
median paired gains of +2.44 and +2.39. The partition fragility therefore modulates the gains by up to about 1 F1
point, but it does not produce them. On PRMBench the partition is stable.

Scope: dev side only. No test file and no test label were opened. `rt_common.labels()` was NOT used, because its
`D.load_pool` reads every answer's gold label before subsetting; dev labels come from the dev replay npz. Labels
are used only to score flags; nothing label-derived enters any fit. The bootstraps are **stability diagnostics of
the fit, not out-of-sample estimates**: each refit is scored on the full dev pool, which contains the resampled
answers. All numbers are development evidence on already-inspected data.

## Parity (s01_parity.py, parity.json)

From this folder's own code path (RankGauss of the dev raw matrix, then the frozen L-SML with `Phase.fit_maps`'
sign rule):

- **PB:** w2 max-abs difference vs. the frozen weights is 0 to 1e-10. The partition is
  `0,3 | 1,4,5 | 2,11,12 | 6,7,8,10 | 9 | 13,14,15` (K=6). Dev F1 is 43.6362, both with the frozen tau and with
  the matched count (k = 1,143 answers).
- **PRMB:** K=6 `0,2,3,4 | 1,5,10 | 6,7,8 | 9 | 11,12 | 13,14,15`, PRMScore 68.9099 (k = 5,444 steps).
- **Named arms:** all 32 red-team arms (real, zero, 20 permuted, 10 noise) rebuilt on dev reproduce the red-team
  dev metric and w2 exactly (max difference 0.0). The real-table score equals `score_corrected` to 1.8e-15.
  The noise arms replay the red-team RNG stream: each test-length draw is generated and discarded, and no test data
  are read.
- **Red-team table:** all three partitions and the quoted w2[9], w2[10] and digit weights are confirmed.

Channels (`ssl_lib.N16`, equal to the npz `names`): 0 q15_H1, 1 q15_VE1, 2 chosen_surprisal, 3 logprob_margin,
4 true_tail50, 5 energy_level, 6 energy_innovation, 7 top15_turnover, 8 top50_js, 9 dominant_freq16, 10 bocpd_p0,
11 realized_z, 12 realized_drv, 13 digit_alternative, 14 digit_spread, 15 digit_alternative_innovation.

## The rule (snapshot fusion_utils.py: lsml_continuous_guarded -> detect_dependent_groups, method='residual')

X is the RankGauss matrix and R = cov(X).

1. **Similarity (Eq. 15).** s_ij = sum over k not in {i,j} and l not in {i,j,k} of |r_ij r_kl - r_il r_kj|.
   Every term vanishes under a pure rank-one cross structure.
2. **Candidates.** For each K = 2..8, run sklearn SpectralClustering(K, precomputed, random_state=42) on
   s + 1e-12. It embeds the channels with the K smallest eigenvectors of the normalized Laplacian, divided by
   sqrt(degree), and takes the best of 10 k-means initializations.
3. **Score.** rho(c) = sum over i != j of (p_ij - r_ij)^2. Here p_ij = u_i u_j inside a group (u is the unit
   leading eigenvector of the zero-diagonal block; a singleton has u = 1). Across groups, p_ij = o_i o_j, where o is
   the unit leading eigenvector of R with the within-group entries masked.
4. **Choice.** K* = argmin rho (strict <, so ties go to the smaller K). There is no threshold and no eigengap
   rule. The degeneracy flag fires only at a relative gap of 1e-9 or less. The output is the best of 7 heuristic
   candidates, not the residual argmin: "SynCal with 9 merged into 6,7,8,10" has rho 25.715, below the chosen
   25.881.
5. **Weights.** W_i = c_g * w_{g,i}. Here w_g is the unit leading eigenvector of the zero-diagonal within-group
   covariance (a singleton has w = 1), and c is the unit leading eigenvector of the zero-diagonal covariance of the
   virtual classifiers xi_g = X_g w_g. A singleton gets its full cross component; a member of a p-group gets about
   c_g / sqrt(p).

**SynCal's margin (PB, math.json).** The residual curve, K = 2..8: 30.42, 27.85, **25.8846 (K=4)**, 26.34,
**25.8808 (K=6)**, 26.16, 26.90. The deciding statistic rho(K6) - rho(K4) = -0.0039 against a threshold of 0, a
relative gap of 1.5e-4. Its group-bootstrap sd is 0.091, so the observed value sits 0.04 sd from the threshold.
K=4 wins in 76% of resamples. The K=4 candidate is the same partition in 400/400 draws: exactly the real-table
partition. With other clustering seeds, 13/200 (6.5%) give K=4.

The normalized-Laplacian spectrum is 0, 0.867, 0.932, 1.013, ..., 1.164. Apart from the first, there is no
eigengap: the channel graph has weak cluster structure. PRMB: K=6 beats K=7 by 6.5e-3, and 200/200 seeds agree.

**Col 9 (s07_weights.py).** As a singleton, W9 = c_9 = 0.184: col 9 covaries positively (0.30-0.42) with every
other virtual classifier. Inside 6,7,8,9,10, W9 = c_g * w_{g,9} = 0.156 * 0.292 = 0.045, because that group's
virtual classifier covaries weakly with the others (0.15, 0.56, 0.08). Col 9's own correlations are unchanged,
yet its weight falls 4x.

**Why noise in 2, 11, 12 regroups the other channels.**

- **(a) Similarity.** Terms touching the trio make up 21-42% (median 33%) of every s_ij among the other 13
  channels. Noise zeroes them.
- **(b) Cluster slots.** The noise columns have s near 0 with everything, so they become near-isolated nodes, and
  each takes a cluster of its own. At K, the other 13 channels get only K-3 groups. In the noise arms, K=6 leaves
  3 groups, the K=4 grouping of the others; K=8 leaves 5, SynCal's grouping. The original near-tie reappears,
  shifted by three singletons.
- **(c) Table arms.** The trio stays one group, but its mean |corr| with the other channels drops from 0.278 to
  0.153-0.189. The same K=4 vs K=6 tie then falls either way, with margins of 7.5e-4 to 3.3e-3.

## Results

**PB dev F1 (SynCal = 43.636).**

| set | n | partitions | F1 min / median / max | share >= 44.9 | share >= 45.87 |
| --- | --- | --- | --- | --- | --- |
| group bootstrap, original head 2 | 400 | K=4 76%, SynCal K=6 18%, `0,3,10` K=6 6% | 42.77 / 43.25 / 44.11 (sd 0.29) | 0 | 0 |
| tiny noise on the L-SML input, sd 1e-4 to 3e-2 | 400 | 105 changed, always to K=4 (1e-4: 0/100; 1e-3: 12/50 all16, 0/50 three) | 43.18 / 43.64 / 43.76 | 0 | 0 |
| tiny noise on the raw columns, sd 1e-3 and 1e-2 | 100 | 83 changed (tie-breaking: corr with x2 drops to 0.61) | 42.94 / 43.16 / 43.71 | 0 | 0 |

**F1 by partition (bootstrap; eta-squared 0.73).**

- K=4: median 43.19 (IQR 43.09-43.30).
- SynCal K=6: 43.68 (43.61-43.78).
- `0,3,10` K=6: 43.93 (43.81-44.01).

SynCal's 43.636 is at the 82nd percentile.

**Named arms (all above 400/400 refits).** Real table 45.87; zero table 44.40; permuted median 44.32; noise arms
44.90-45.95.

**Paired bootstrap (s06; 200 draws; same resamples; the table is re-estimated on each).**

| arm | F1 median [2.5%, 97.5%] | paired delta vs original: median [2.5%, 97.5%] | share > 0 |
| --- | --- | --- | --- |
| original | 43.25 [42.90, 43.89] | | |
| real table | 45.71 [44.92, 46.10] | +2.44 [+1.22, +3.03] | 200/200 |
| zero table | 44.57 [44.32, 44.86] | +1.28 [+0.61, +1.81] | 200/200 |
| noise seed 0 | 45.72 [44.83, 46.02] | +2.39 [+1.26, +2.94] | 200/200 |

Within the real-table arm, F1 also clusters by partition: K=4 has median 45.83 (125 draws) and SynCal-like K=6
has 45.11 (62 draws).

**Forced-partition swaps (math.json).** With SynCal's partition held fixed, the arm matrices still give:

- real table: 44.96 (+1.32);
- zero table: 44.09;
- noise arms: 44.86-45.06;
- permutations: 43.28-45.41.

The arms' own partitions applied to the ORIGINAL matrix give 41.93-43.93 (real-table partition: 43.18). The flip
adds -0.28 to +1.09 on top of the matrix change.

**Permuted tables.** The 4 that keep bucket 0 in place (p[0] = 0) are exactly the 4 that land on K=4. They are also
the 4 best with SynCal's partition held fixed (45.22-45.41, against 43.28-44.45).

**PRMB.**

- 94% of 200 refits keep SynCal's partition; the perturbations change it 0/160 times.
- PRMScore spans 68.77-69.03 (sd 0.05), with eta-squared 0.08 for partition.
- All arms (67.45-68.66) fall below every refit, so their PRMB losses are not fit noise either.

## What is established, what is association, what was not done

**Established (dev, this data):**

- The PB head-2 partition decision is a near-tie, and it flips under resampling, tiny noise or a clustering seed.
- Those flips move F1 by at most about 1.3 points (42.77-44.11) and never reach the arms' 44.40-45.95.
- The real-table and noise gains survive fit resampling in 200/200 paired draws, and the noise placebo matches the
  real table.
- With the partition held fixed, most of each gain remains.

**Association only:**

- Across bootstrap refits, F1 correlates with w2[9] (r = 0.81) and with the digit mean (r = -0.77). The arms move
  the other way (w9 = 0.035 with the higher real-table F1), so col 9's weight is not the lever.
- Every arm lowers the trio's coupling to the other channels; this co-occurs with the gains, but is not shown to
  cause them.
- In the permutations, the step-0 table entry co-occurs with both the matrix gain and the K=4 flip.

**Not done:**

- No test evaluation (by rule).
- No out-of-sample estimate.
- No fix was tested.
- The paired bootstrap covers PB, 200 draws and 4 arms only.
- No other L-SML settings were tried (loading scale, K range).

**Fixes to consider (untested).**

- Consensus or bagged partition, or bagged w2, over group bootstraps. Note that the stable K=4 partition scores
  lower on the original matrix (43.19).
- A tie tolerance on the residual choice near the bootstrap sd of the relative gap (3.6e-3), with a fixed
  tie-break.
- A weight rule without the singleton discontinuity, for example per-channel cross loadings.
- Making degeneracy reporting meaningful: 1.5e-4 passes the 1e-9 flag.
- Evaluating column corrections at a fixed partition, and against the paired fit distribution.

## Files

| script | output | what it does |
| --- | --- | --- |
| `ps_common.py` | | shared code |
| `s01_parity.py` | `parity.json` | parity |
| `s02_math.py` | `math.json` | rule, margin, seeds, arms, swaps |
| `s03_bootstrap.py` | `bootstrap_{bench}.json[l]` | bootstrap of the original head 2 |
| `s04_perturb.py` | `perturb.json` | perturbations |
| `s05_summary.py` | `summary.json` | summary tables |
| `s06_paired_bootstrap.py` | `paired_bootstrap_processbench.json[l]` | paired bootstrap |
| `s07_weights.py` | `weights_mechanics.json` | weight mechanics |

Each script has a `.log`. Run with `.venv/bin/python -B <script>` from this folder.
