# SynCal-step0-stable-v1: a global head with a consensus partition and a step-0 term (dev protocol, 2026-12-02)

**Status.**
- **Stage A** wrote the first version of this protocol, the infrastructure and the parity gates, before any labelled
  number of a new arm existed. It is committed as 3eed847e, tag `step0-stable-stageA`.
- **Stage B1 (this revision)** applies the orchestrator's decisions of 2026-12-02 (see "Stage A record and decisions"),
  then fits and freezes every arm label-free.
- **Stage B2** scores once from the frozen arrays, and only after the orchestrator's go-ahead.
- Everything runs on the dev side only.

## Why

Step 535 (`results/ssl_placebo_mechanism_v1_2026-12-02/README.md`, ProcessBench dev, label-using) found two defects in
SynCal's global head (head 2):

- **It over-flags step 0.** It places 225 first flags at step position 0, of which 49 are correct. Only 129 of the
  1,095 erroneous answers start there.
- **Its L-SML partition sits on a near-tie.**
  - Six groups beat four by a relative residual gap of 1.5e-4.
  - Four groups win in 76% of question-group bootstrap refits.
  - A refit can therefore move F1 by about one point by luck alone.

This protocol tests one head that addresses both:

- a partition chosen by resampling consensus;
- a label-free step-0 centering of the three surprise columns.

It keeps all 16 original channels, because the surprise trio (channels 2, 11 and 12) carries information on PRMBench.

## Prior knowledge and disclosures (dev numbers already known before this protocol)

- **Partition.** Under the four-group partition, the original columns scored 43.18 PB F1, -0.46 against SynCal
  (Step 535, `factorial/`). On PB the consensus (§1) is that partition, so S1's PB result is known in advance. The
  orchestrator accepted this as a rigor fix.
- **Step-0 penalty.**
  - On SynCal's original score, a step-0 penalty sized to 144 step-0 first flags gave +0.69 [-0.56, +1.97].
  - Sizes from 0.1 to 1.0 SD gave -0.02 to +1.65 (`decisions/`).
  - Here the size comes from the label-free rule in §2. It is not chosen from that sweep.
- **The step-0 rule itself was chosen after Step 535's label-using diagnostics.**
  - The rule is specific to three channels: 2, 11 and 12. Step 534 had already singled them out for position
    correction.
  - Its feature-only alternatives, and why they were not used, are kept in "Stage A record and decisions".
- **PRMBench.** The partition is stable there (relative margin 6.5e-3), and the step-0 penalty was neutral (+0.03).

## Arms

Every arm changes head 2 only.
- Head 1 and the GAP candidate flags are SynCal's frozen dev flags in every arm.
- The head-2 input `x2` is RankGauss of the 16 original channels, with the dev pool as reference.
- The centered input `x2c` is `x2` with the trio's step-0 term removed (§2).

| id | role | head 2 |
| --- | --- | --- |
| C | **primary candidate `SynCal-step0-stable-v1`** | consensus partition (§1) + L-SML weights under it, fitted on `x2c` (§3) |
| S1 | secondary variant (ablation) | consensus partition + L-SML weights fitted on `x2`; no step-0 term |
| S2 | secondary variant (ablation) | SynCal's frozen head-2 weights, no refit, applied to `x2c` (the term at fixed weights) |
| R1 | reference | frozen SynCal (fixed tau 1.40236 PB / 2.03531 PRMB) |
| R2 | reference | SynCal-corrected-global-v1 (Step 534 recipe; FROZEN `corrected_global` flags) |
| R3 | reference | simple mean of the 16 channels of `x2c`, oriented by its correlation with head 1's dev score |
| R3b | reference | the same simple mean of `x2`, without the step-0 term |
| P1-last, P1-step1, P2, P3 | placebos | see "Placebos" |

## Fitting

Every fitted quantity is label-free and fitted on the dev pool only. The constants are fixed here. The order of
operations is: partition (§1), then step-0 term (§2), then weights (§3).

**1. Consensus partition** (found on the uncentered input).
- **Resamples.** Draw B = 200 bootstrap resamples of dev question groups, with seed 20261204 (PB) and 20261205 (PRMB).
- **Partition per resample.**
  - Fit RankGauss on the resample.
  - Apply the frozen free L-SML group rule (`L.lsml`, lowest residual over spectral proposals for K = 2..8) to get a
    partition.
- **Co-assignment.** `A_ij` is the share of the 200 partitions in which channels i and j share a group.
- **Consensus.** The connected components of the graph whose edges are `A_ij > 0.5`.
- **Fallback.** If the consensus has fewer than 2 or more than 8 groups, use the most frequent bootstrap partition.
  Break ties by fewer groups, then lexicographically.
- **Why.** The free rule picks the lowest residual, so a gap of 1.5e-4 decides it. The consensus instead asks which
  grouping most resamples agree on.

**2. Step-0 term: trio-only column centering of the head-2 input.**
- **Delta.** For each channel c in {2, 11, 12} (chosen_surprisal, realized_z, realized_drv), take `x2` (RankGauss with
  the dev reference):
  `delta_c = median(x2[position 0, c]) - median(x2[positions >= 1, c])`, over all dev steps, with no labels.
- **Centering.** `x2c = x2`, except that `delta_c` is subtracted from channel c at position 0 only. The sign is kept as
  estimated.
- **Where it is applied.** The term is applied to the input before any weight fit.
  - C fits its weights on `x2c`.
  - S2 keeps SynCal's frozen weights.
  - R3 averages `x2c`.
  - The secondary operating point subtracts the same three deltas at prefix position 0.
- **Why.** In the head-2 input, the trio's step-0 medians sit +0.31 to +0.87 above their later-step medians. The other
  channels' step-0 shifts include the digit channels at about -0.6, which offset the trio in any all-channel rule
  (Stage A record).
- **Disclosure.** This rule was chosen after Step 535's label-using diagnostics, and it is specific to three channels.

**3. Weights.**
- Fit L-SML under the consensus partition (`L.lsml(x2c, groups=...)`, i.e. `lsml_continuous_guarded`) on the full
  dev `x2c`.
- Use the sign rule of `Phase.fit_maps`: orient by the correlation with head 1's dev score.

## Placebos

Each placebo follows C's procedure. Only the stated element is changed.

| id | placebo | what it rules out |
| --- | --- | --- |
| P1-last | the same three deltas subtracted at each **answer's last step** instead of step 0, then C's weight fit and score (one-step answers: last step = step 0) | that a penalty of this size at one step per answer helps wherever it sits (the count is matched) |
| P1-step1 | the same three deltas subtracted at **step 1** instead of step 0, then C's weight fit and score (one-step answers get no shift) | "step 0 specifically" against "an early step" |
| P2 | 20 distinct random partitions with the consensus group sizes (seed 20261206; a draw equal to the consensus or to an earlier draw is redrawn). Weights under each are fitted on `x2c` | that any fixed partition of these sizes does as well, i.e. that the consensus grouping itself is irrelevant |
| P3 | channels 2, 11 and 12 replaced by iid N(0,1) (5 seeds, `default_rng(3000 + s)`). Then RankGauss refitted, the trio deltas re-estimated by §2 on the noisy input, and weights under the consensus partition fitted on its centered input | that C's PB gain comes from discarding the trio's content (Step 535: removal helps PB and hurts PRMBench) |

## Operating points

- **Primary: SynCal's count on the same pool.** Use `G.transfer` with the midpoint threshold: 1,143 opened answers on
  PB, 5,444 flagged steps on PRMB.
- **Secondary: standalone rule-C recalibration on the existing prefix pseudo-benchmark.**
  - The arm's head-2 score is computed on the archived prefix matrix (`*_SYNTHETIC.npz`, the pairs that reproduce rule
    C's tau), exactly as rule C used it. DEC1's rebuilt prefix `realized_z` is not used, so R1's own calibration is
    the matched reference.
  - For C and S2, the dev-fitted trio deltas are subtracted at prefix position 0. S1 has no term.
  - tau comes from `A.calibrate`, rule C's single calibration over all pairs.
  - Arms: C, S1 and S2. R1 is this rule by definition.
  - **Known bias:** the prefixes stop at step k, so this design over-represents early steps (Step 535, clean-host
    study).

## Endpoints and verdicts

- **Primary.** PB official F1, C minus R1, at the primary operating point.
  - Use a paired question-group bootstrap: `Pos.Boot`, 2,000 draws, seed 20261118.
  - The CI comes from the percentiles of the resampled draws, as Step 534 did.
- **Non-inferiority.** PRMScore, C minus R1, with margin -0.50.
- **Strict verdict.** The PB two-sided 95% lower bound is above 0, and the PRMScore lower bound is above -0.50.
- **One-sided verdict.** Fewer than 5% of the PB bootstrap deltas are <= 0, and fewer than 5% of the PRMScore deltas
  are <= -0.50.
- **Both verdicts are reported.** Omri decides which bar applies.
- **Secondary contrasts** (reported, no verdict):
  - C vs S1: the step-0 effect under the stable partition.
  - S2 vs R1: the step-0 effect under SynCal's partition at fixed weights.
  - S1 vs R1, C vs R2, C vs R3, R3 vs R3b.
  - C vs P1-last, C vs P1-step1, and C vs each P3 seed.
  - C's rank among the 20 P2 partitions.
  - The same rows at the secondary operating point, for C, S1 and S2 against R1.
- **PB breakdown.** Exact first-error hits, clean answers left unflagged, step-0 first flags, and the per-subset F1.

## Stability endpoint

The fit is label-free; the scoring uses labels.

- **Resamples.** Draw 200 outer question-group bootstrap resamples (seed 20261207).
- **Refits.** On each resample b, refit two procedures:
  - **SynCal's head-2 procedure** (free rule). Its sign comes from head 1 refitted on the resample, as in `G.fit_maps`.
  - **C's procedure:**
    1. a consensus from 50 inner resamples on the uncentered input (seed `20261207 * 1000 + b`);
    2. the trio deltas (§2) estimated on the resample's input;
    3. the weights on its centered input;
    4. the same sign rule.
  - The units of an inner resample are the outer draw's group instances, so a group drawn twice counts as two units.
- **Scoring.** Apply each refit to the full dev pool and score it at the matched count. C's refit centers the full-dev
  input with its own deltas.
- **Ties (found in B1, before any scoring).** On PRMB, 2 of the 200 SynCal-procedure refits (draws 35 and 90) have a
  tie at the threshold, so they open 5,443 steps instead of 5,444. They are scored as frozen. No C refit and no PB
  refit has a tie.
- **Report:**
  - the 5%, 50% and 95% quantiles and the sd of PB F1 and PRMScore, for both procedures;
  - partition agreement with the full-dev partition, as a share of identical partitions and as the mean adjusted Rand
    index.
- **This is a stability diagnostic.** The scored pool contains the resampled answers.

## Cross-fitted secondary

- **Folds.** Two folds by question group (seed 20261208): permute the unique groups, and the first half is fold A.
- **Fitting.** For each fold, fit the following on the other (training) fold:
  - RankGauss;
  - the partition: a consensus with B = 200 on the training fold, seed 202612080 when fold A is held out and 202612081
    when fold B is;
  - the trio deltas;
  - the weights;
  - the sign, from frozen head 1's score on the training rows.
- **Scoring.**
  - Score the held-out fold at frozen SynCal's count within that fold, with the training deltas at held-out position 0.
  - Head 1 stays SynCal's frozen, label-free head.
- **Arms.** C, S1, and SynCal's procedure refitted the same way (free rule, no step-0 term).
- **Contrast.** C minus the SynCal refit, over all dev answers after the folds are combined, with the paired bootstrap
  above.

## Stage A record and decisions

**Stage A numbers** (feature-only; `stageA_design.json`, `stageA_step0_rules.json`).
- **The retired score-level rule.** This was the first §3: the median of the head-2 score, at position 0 minus
  positions >= 1, over all steps.
  - PB: +0.06 SD on S2 and +0.08 SD on C. Step-0 first flags at SynCal's count fell from 225/223 to 213/206.
  - PRMB: -0.41 SD, i.e. a boost. Step-0 first flags rose from 95 to 159.
  - Step 535's label-using sweep on PB gave -0.02 at 0.1 SD.
- **Why it was nearly inert.**
  - Among GAP candidates, step 0 already exceeds SynCal's threshold less often than later steps: 37% vs 62% on PB,
    33% vs 68% on PRMB.
  - So rules restricted to candidates raise step 0 on both benchmarks: PB to 333-342 step-0 first flags, PRMB to
    186-190.
- **Column-level centering over all 16 channels.** PB +0.08 to +0.10 SD; PRMB -0.49 SD (a boost).
- **Trio-only column centering (the adopted rule).**
  - In Stage A it was evaluated as a score shift at fixed weights, `sum_c w_c * delta_c`, with the same median
    estimator.
  - PB +0.19 SD with SynCal's weights, giving 176 step-0 first flags. +0.25 SD with the four-group weights fitted on
    `x2`, giving 162.
  - PRMB +0.14 SD, giving 81, which is Step 534's own count.
  - Under the final definition, S2 is unchanged (176 on PB). C refits its weights on `x2c`, so its count is reported
    at the freeze.

**Consensus partitions.**
- **PB.** 0,1,3,4,5 | 2,11,12 | 6,7,8,9,10 | 13,14,15. It matches 75.5% of 200 resamples, and the nearest
  co-assignment to 0.5 is 0.755.
- **PRMB.** SynCal's own partition, matching 93% of resamples, with a margin of 0.46.
  - There, S1 equals R1.
  - C differs from S2 only through the refit of the weights on `x2c`.

**Orchestrator decisions (2026-12-02).**
- Option (c): trio-only column centering, defined as in §2. The score-level rule is retired.
- The consensus partition is accepted, with the known -0.46 disclosed.
- C vs S1 is added to the secondary contrasts.
- P1 has two rows: last step and step 1.

## Freeze and scoring order (Stage B)

1. **B1: fit and freeze.** Fit every arm label-free, at both operating points, together with the cross-fitted arms and
   the 200 stability refits. In this step the label loaders are replaced by functions that raise. Write:
   - `FROZEN_<bench>_dev.npz`: scores and flags of every arm, the cross-fit arms and the fold mask;
   - `FROZEN_<bench>_stability.npz`: flags, partitions, deltas and weights of every refit;
   - `FREEZE.json`: hashes of the protocol, code, inputs and frozen arrays, plus the fitted partitions, deltas,
     weights, thresholds and step-0 first-flag counts.
2. **B2: score.** Score once from the frozen arrays, after the go-ahead. No arm, constant or endpoint changes after B1.

## Scope

- **Data.** Dev side only: PB 1,695 answers (12,703 steps) in 1,423 question groups, PRMB 3,499 answers (47,593
  steps) in 354 question groups. These data were already inspected, so this is development evidence only.
- **Test side.** The test side stays closed. A frozen candidate goes to untouched confirmation data only by Omri's
  decision.
