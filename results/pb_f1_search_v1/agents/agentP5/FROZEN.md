# agentP5 frozen variants: head-2 score construction (written 2026-11-22 11:26 IST, before any label of these variants was read)

**Labels read so far by agentP5 code:** only the brief's parity gate (`parity.py`: RA.score_flags of Rule C's
`flagsC` and of `f0`; PASS, `out/PARITY.json`). Every other script (`check_lib.py`, `check_fast.py`, `explore*.py`,
`freeze_flags.py`) calls `p5lib.build`, which **deletes** `lab, err, y_ans, wrong_step, clean_step, keep, cls` from the
dev pool right after `load_dev` and keeps only `W` of load_dev's labelled `ev0`; any label access would raise. No
labelled number of any variant below has been computed. The variants' real dev flags are already computed and
hashed (bottom of this file). Nothing below changes after this file is written.

## What stays fixed (Rule C's structure)
- Head 1: s0 and GAP flags f0, unchanged.
- Rule: keep a GAP flag only where sg_new > tau_new; no surviving flag -> "no error" (-1); otherwise the earliest
  surviving flag.
- tau_new: Rule C's frozen procedure, re-run for each new sg with agentS2/pseudo.py's own functions. tau = (1 - beta)
  quantile of sg_new over the GAP-flagged pseudo-clean steps of the matched-prefix pseudo-benchmark (V3 and V4 pairs,
  k >= 1, parent prefix 0..k vs child prefix 0..k, realized_z re-standardised in the prefix). beta on the .01 grid
  maximizes the PB-style pseudo-metric (PB) or the PRMScore-style pseudo-metric (PRMBench). Ties go to the largest
  beta. The same procedure runs on each benchmark separately.
- Check: the reference head (RankGauss(dev pool) @ Wg) re-run through my code reproduces Rule C bit for bit:
  - pseudo sg and flags equal agentS2's stored arrays;
  - beta .51 / tau 1.4024 (PB) and .46 / 2.0353 (PRMBench);
  - real flags equal `flagsC` exactly.

## The three variants (only the construction of sg changes)
Common pieces:
- The inputs are the same 16 channels, through the same dataset RankGauss fitted on the benchmark's real dev pool
  (G = `AnswerModel.rg`, digit channels over active steps).
- Every head is fitted label-free on the real dev pool of the benchmark. It is applied as a fixed map to the real dev
  steps and to the pseudo prefixes.
- Final orientation: higher = riskier, by the sign of corr(sg, s0) on the real pool, as for Rule C.

**V1 `V1_regroup_parisi_sml`.**
1. C4 orientation: column j is negated when corr(G_j, s) < 0, with s = the L-SML score of G (`lsml_linear(G)`).
2. Each oriented column is standardized over the real pool, giving Z.
3. Partition: L-SML group detection re-run on Z (`lsml_linear(Z)['groups']`).
4. Within each group of >= 3 members, weights are |u| / sum|u|, with u the Parisi off-diagonal rank-one fit of
   cov(Z_group) (my re-implementation of `rank_one_offdiag`). Pairs and singletons get equal weights.
5. Group score = Z_group @ w, standardized over the real pool.
6. Cross-group weights: the leading eigenvector of the zero-diagonal covariance of the standardized group scores,
   with majority-positive sign. This is the SML step, the same estimator as L-SML's cross stage, but applied to
   standardized group scores.
7. sg = group scores @ cross weights.

Fitted groups:
- PB: K = 4, [0,1,3,4,5] [2,11,12] [6,7,8,9,10] [13,14,15];
- PRMBench: K = 7.

**V2 `V2_parisi_sml`.** As V1, but with the partition of Rule C's head 2 (`AnswerModel.gmeta`, K = 6 on both
benchmarks).

**V3 `V3_c4u_levels_jumps`.** A C4.U-style head (my re-implementation of steps 3-7 of RECIPE.md, without a PRM) on
32 columns: G plus 16 jump columns.
1. Jump columns: J_t = G_t - mean(G_0 .. G_{t-1}) within the answer (causal), with J_0 = 0. Each column goes through
   RankGauss fitted on the real pool.
2. The L-SML partition of the 32 columns (`lsml_linear`).
3. C4 orientation by corr with the L-SML score, then standardization over the real pool.
4. Parisi |u| weights within groups of >= 3; equal weights for pairs and singletons.
5. Standardized group scores.
6. Group votes = sign of sum w_i v_i, with member votes v_i = the GAP flags of the oriented column within each answer
   (as C4.U).
7. Jaffe-2015 spectral estimates (psi, eta) on the group votes over the real pool's steps. The anchor is the group
   whose score is most correlated with s. This is my re-implementation of `spectral_binary`.
8. sg = sum_k lw_k * group score_k, with lw_k = (logit psi_k + logit eta_k) / 2 and psi, eta clipped to [.001, .999].

Fitted heads:
- PB: K = 7, prevalence .260;
- PRMBench: K = 7, prevalence .187;
- all lw > 0.

Chosen parameters (label-free; `out/FROZEN_PARAMS.json`):

| variant | PB beta / tau | PB pseudo max | PB real 0-flag share | PRMB beta / tau | PRMB pseudo max | PRMB real 0-flag share |
|---|---|---|---|---|---|---|
| Rule C (reference) | .51 / 1.4024 | 29.61 | .326 | .46 / 2.0353 | 58.53 | .176 |
| V1 | .46 / 0.8849 | 31.07 | .369 | .45 / 1.4340 | 58.79 | .153 |
| V2 | .54 / 0.7643 | 30.29 | .301 | .43 / 1.3927 | 59.01 | .167 |
| V3 | .46 / 4.3062 | 32.48 | .303 | .48 / 4.3755 | 59.54 | .113 |

## How the variants were chosen (label-free only)
I explored **49 head-2 designs** label-free (`out/EXPLORE_r1..r7*.json`):
- weights: C4.U Parisi/Jaffe, Parisi + SML, rank-one cross, L-SML-within + standardized cross, regrouping, equal-cross
  controls;
- normalization: position-, length- and relative-position-conditional RankGauss;
- extra inputs: jumps vs the running mean, vs the previous step, vs the running max; running max; four step-0
  conventions; sums;
- view splits: token vs step views, sum, min, constrained partitions.

Quality was measured on the synthetic pairs:
- child-vs-parent separation at k (paired), overall and for V3 and V4 pairs;
- the pseudo-metric maximum with tau re-chosen;
- a 100-200-draw parent-group bootstrap of the pseudo-metric difference vs Rule C's head, with beta re-chosen in
  every draw;
- contamination-reduced pairs (the parent's first GAP flag after k);
- the post-k reaction on full children;
- the real first-flag position distribution (unlabeled).

**Finding that shaped the choice (label-free).**
- No design raised the paired child-vs-parent separation at k. Reference: .956 PB / .865 PRMB; all designs
  .92-.96 / .70-.87.
- The jump designs top the frozen pseudo-metric on PB (+2 to +3.7 points).
- The pseudo-benchmark has no first error at step 0 (k >= 1 by construction). Jump inputs with J_0 = 0 remove almost
  all step-0 flags: real PB answers predicted at step 0 fall from 13.3% to 0.5%.
- When step-0 GAP flags are removed for every design (the "level field"), Rule C's own head rises from 29.61 to 33.22
  on the PB pseudo-metric. The jump heads then fall to or below it.
- So their pseudo gain on PB is a step-0 effect that the pseudo-benchmark cannot validate.

**Two-stage selection rule (label-free), used for V1 and V2.**
- (a) As-is pseudo-metric vs Rule C's head (the frozen procedure): bootstrap P(diff <= 0) < .05 on both benchmarks.
- (b) Level field (step-0 GAP flags dropped from the pseudo answers, tau re-chosen): mean difference > 0 on both
  benchmarks.
- Rank by the sum of the level-field gains.

Result (200 draws, `out/EXPLORE_r7_finalists.json`):

| head | PB as-is | PB level field | PRMB as-is | PRMB level field |
|---|---|---|---|---|
| V1 | +1.53 [+.48, +2.69], P .005 | +1.26 [+.30, +2.29] | +.29 [-.02, +.53], P .040 | +.23 [-.01, +.49] |
| V2 | +.75 [-.11, +1.62], P .045 | +.72 [+.06, +1.42] | +.50 [+.26, +.78], P .000 | +.42 [+.13, +.71] |
| lsml-within + standardized SML cross | +.79, P .045 | +.53 | +.49 | +.41 |

The third row ranked third by the rule; it was not taken.

**V3 is included outside that rule, as a pre-registered test of the blind spot.**
- It is the frozen procedure's own top design as-is on both benchmarks: PB +2.92 [+1.71, +4.07], PRMB +1.02
  [+.62, +1.45].
- It is the C4.U-style recipe the brief names, plus jump inputs.
- It fails stage (b) on PB: -0.52 [-1.59, +.48]. PRMB level field: +.60 [+.26, +.96].
- **Prediction declared now:** V3's PB result depends on how many real first errors sit at step 0. If they are
  common, V3 loses PB error accuracy; the pseudo-benchmark cannot see this.

## Metadata use (declared)
- V3 uses within-answer step order: causal jumps, with J_0 = 0 because step 0 has no history. It therefore uses step
  position implicitly at step 0.
- The PB subset name is used only inside the frozen PB pseudo-metric, as for Rule C.
- No answer length is used.

## Self-supervision signal and why it should transfer
- The signal is Rule C's matched-prefix pseudo-benchmark: synthetic V3 (number edit) and V4 (foreign step)
  corruptions at a known step k, against the parent's real prefix of the same length.
- V1 and V2 change only how the 16 channels are weighted. A per-group-standardized cross-group fit stops the
  near-zero weights that L-SML gave the energy/turnover/JS/BOCPD group, and those channels react to the corruptions.
- The reason to expect transfer is that the gain holds on both benchmarks and on the step-0-free field. It is a
  global-separation change, not a position effect.
- V3's jump inputs encode the observation that real first errors are a jump on all channels (SSL line).

## Pre-declared evaluation (`eval.py`, written after this file; the only code that reads labels)
- Load: `load_dev(bench, draws=2000)` (group bootstrap; row 0 = point).
- Arms: Rule C (`agentS2/out/RULES_<bench>.npz` flagsC), no gate (f0), V1, V2, V3 (`out/FLAGS_<bench>.npz`; hashes
  checked).
- Per arm:
  - PB: F1 [95% CI], per-subset F1, err-acc, clean-acc, SLA, 0-flag share.
  - PRMBench: PRMScore [95% CI], 0-flag share, flag rate, TPR / FPR on error steps.
- Paired differences vs Rule C and vs no gate: delta, 95% group-bootstrap CI, and the Bonferroni 98.33% CI over the
  3 variants (quantiles .00833 / .99167 of the draws).
- **Promising** (brief): PB F1 - Rule C 95% lower bound > 0, AND PRMB PRMScore - Rule C >= -0.20 with 95% upper bound
  > 0.
- Post-evaluation diagnostics, label-using and marked, with no change to any rule:
  - share of PB erroneous answers whose first error is at step 0;
  - V3's step-0 hits lost / clean answers gained;
  - each variant's real-label beta curve (synthetic vs real optimum).

## Hashes (sha256)
- p5lib.py `19cecae371b0d009d99c4790999b3634092b17a9d1f7a166535e838b3e09a754`
- freeze_flags.py `be2d39ec8efeaac3dd5615b778d9200189116b229596bc7796c08afefe00e051`
- explore.py `7d6e5740a47d4e4932911a973866a07e7aa7073c039841cf258be01ca70b8c44`
- out/FLAGS_processbench.npz `849706b67662f43135f8ffb2c839fade2b7875c44f15ca4f559e47019fa08c93`
- out/FLAGS_prmbench.npz `eed158a44adb2bb3fb8e3a36cd4fa7ce1dc28e9d0d8384cdfa73a03f85b3484c`
- packbits flags sha256:
  - PB: V1 `2c50b691...`, V2 `de494fe4...`, V3 `dee42b5b...`;
  - PRMB: V1 `78278a8f...`, V2 `345a1977...`, V3 `3da77381...`.
  - Full values are in `out/FROZEN_PARAMS.json` (sha256 `bf13fba2...af74`).
