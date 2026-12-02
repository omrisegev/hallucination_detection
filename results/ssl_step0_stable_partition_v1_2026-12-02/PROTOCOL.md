# SynCal-step0-stable-v1: a global head with a consensus partition and a step-0 term (dev protocol, 2026-12-02)

**Status.**
- Stage A covers this protocol, the infrastructure and the parity gates. It was written before any labelled number of a
  new arm existed.
- Stage B (freeze, then score) starts only after the orchestrator's go-ahead.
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
- a single label-free step-0 centering.

It keeps all 16 original channels, because the surprise trio (channels 2, 11 and 12) carries information on PRMBench.

## Prior knowledge (dev numbers already known before this protocol)

- **Partition.** Under the four-group partition, the original columns scored 43.18 PB F1, -0.46 against SynCal
  (Step 535, `factorial/`).
- **Step-0 penalty.**
  - On SynCal's original score, a step-0 penalty sized to 144 step-0 first flags gave +0.69 [-0.56, +1.97].
  - Sizes from 0.1 to 1.0 SD gave -0.02 to +1.65 (`decisions/`).
  - Here the size comes from the label-free rule in "Fitting" §3. It is not chosen from that sweep.
- **PRMBench.** The partition is stable there (relative margin 6.5e-3), and the step-0 penalty was neutral (+0.03).

## Arms

Every arm changes head 2 only.
- Head 1 and the GAP candidate flags are SynCal's frozen dev flags in every arm.
- The head-2 input is RankGauss of the 16 original channels, with the dev pool as reference, unless the arm says
  otherwise.
- A step-0 term, where present, is fitted on that arm's own dev score.

| id | role | head 2 |
| --- | --- | --- |
| C | **primary candidate `SynCal-step0-stable-v1`** | consensus partition (§1) + L-SML weights under it (§2) + step-0 centering (§3) |
| S1 | secondary variant (ablation) | consensus partition + weights, no step-0 term |
| S2 | secondary variant (ablation) | SynCal's frozen head 2 + step-0 centering |
| R1 | reference | frozen SynCal (fixed tau 1.40236 PB / 2.03531 PRMB) |
| R2 | reference | SynCal-corrected-global-v1 (Step 534 recipe; FROZEN `corrected_global` flags) |
| R3 | reference | simple mean of the same 16 RankGauss channels (oriented by its correlation with head 1's dev score) + step-0 centering |
| R3b | reference | the same simple mean, without the step-0 term |
| P1, P2, P3 | placebos | see "Placebos" |

## Fitting

Every fitted quantity is label-free and fitted on the dev pool only. The constants are fixed here.

**1. Consensus partition.**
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

**2. Weights.**
- Fit L-SML under the consensus partition (`L.lsml(x2, groups=...)`, i.e. `lsml_continuous_guarded`) on the full dev
  RankGauss matrix.
- Use the sign rule of `Phase.fit_maps`: orient by the correlation with head 1's dev score.

**3. Step-0 centering.**
- Let `sg` be the arm's head-2 score on the dev steps. Then `delta = median(sg at position 0) - median(sg at positions
  >= 1)`, over all dev steps, with no labels.
- The centered score is `sg - delta` at position 0, unchanged elsewhere. It is applied with its sign.
- **Why.** Under a position null with no labels, a first step should score like the later steps. This is one number,
  not a table.

## Placebos

Each placebo is fitted by the same label-free procedure.

| id | placebo | what it rules out |
| --- | --- | --- |
| P1 | C's score, with C's delta subtracted at the **last step** of each answer instead of step 0 | that one penalized step per answer, of this size, helps wherever it sits (the count is matched) |
| P2 | 20 distinct random partitions with the consensus group sizes (seed 20261206; a draw equal to the consensus or to an earlier draw is redrawn), weights under each, then step-0 centering | that any fixed partition of these sizes does as well, i.e. that the consensus grouping itself is irrelevant |
| P3 | channels 2, 11 and 12 replaced by iid N(0,1) (5 seeds, `default_rng(3000 + s)`), RankGauss refitted, weights under the consensus partition, then step-0 centering | that C's PB gain comes from discarding the trio's content (Step 535: removal helps PB and hurts PRMBench) |

## Operating points

- **Primary: SynCal's count on the same pool.** Use `G.transfer` with the midpoint threshold: 1,143 opened answers on
  PB, 5,444 flagged steps on PRMB.
- **Secondary: standalone rule-C recalibration on the existing prefix pseudo-benchmark.**
  - The arm's head-2 score is computed on the archived prefix matrix (`*_SYNTHETIC.npz`, the pairs that reproduce rule
    C's tau), exactly as rule C used it. DEC1's rebuilt prefix `realized_z` is not used, so R1's own calibration is
    the matched reference.
  - The same delta is applied at prefix position 0.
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
  - C vs R2, C vs R3, R3 vs R3b, S1 vs R1, S2 vs R1;
  - C vs P1, and C vs each P3 seed;
  - C's rank among the 20 P2 partitions.
- **PB breakdown.** Exact first-error hits, clean answers left unflagged, step-0 first flags, and the per-subset F1.

## Stability endpoint

The fit is label-free; the scoring uses labels.

- **Resamples.** Draw 200 outer question-group bootstrap resamples (seed 20261207).
- **Refits.** On each resample, refit two procedures:
  - SynCal's head-2 procedure (free rule);
  - C's procedure: a consensus from 50 inner resamples (seed `20261207 * 1000 + b`), then the weights, the sign (head 1
    refitted on the resample, as in `G.fit_maps`) and delta, fitted on the resample's own score.
  - The units of an inner resample are the outer draw's group instances, so a group drawn twice counts as two units.
- **Scoring.** Apply each refit to the full dev pool and score it at the matched count.
- **Report:**
  - the 5%, 50% and 95% quantiles and the sd of PB F1 and PRMScore, for both procedures;
  - partition agreement with the full-dev partition, as a share of identical partitions and as the mean adjusted Rand
    index.
- **This is a stability diagnostic.** The scored pool contains the resampled answers.

## Cross-fitted secondary

- **Folds.** Two folds by question group (seed 20261208): permute the unique groups, and the first half is fold A.
- **Fitting.** For each fold, fit RankGauss, the partition (a consensus with B = 200 on the training fold, seed
  202612080 when fold A is held out and 202612081 when fold B is), the weights, the sign and delta on the other fold.
  The sign uses frozen head 1's score on the training rows.
- **Scoring.** Score the held-out fold at frozen SynCal's count within that fold. Head 1 stays SynCal's frozen,
  label-free head.
- **Arms.** C, S1, and SynCal's procedure refitted the same way.
- **Contrast.** C minus the SynCal refit, over all dev answers after the folds are combined, with the paired bootstrap
  above.

## Open design questions (Stage A, feature-only; to be settled before the freeze)

The numbers below come from `stageA_design.json` and `stageA_step0_rules.json`. They are feature-only.

**1. The step-0 rule in "Fitting" §3 is nearly inert on PB and raises step 0 on PRMB.**
- **As written.** The score-level median over all steps gives:
  - PB: +0.06 SD on S2 and +0.08 SD on C. Step-0 first flags at SynCal's count fall from 225/223 to 213/206.
  - PRMB: -0.41 SD, i.e. a boost. Step-0 first flags rise from 95 to 159.
  - Step 535's label-using sweep on PB gave -0.02 at 0.1 SD.
- **Why.** Among GAP candidates, step 0 already exceeds SynCal's threshold less often than later steps: 37% vs 62% on
  PB, 33% vs 68% on PRMB. Rules restricted to candidates therefore raise step 0 on both benchmarks: PB to 333-342 step-0
  first flags, PRMB to 186-190.
- **Where the step-0 excess sits.** In the head-2 input, the trio's step-0 medians are +0.74, +0.31 and +0.87 above
  later steps (PB). The digit channels are about -0.6 below.
- **Column-level centering.** This moves each channel's step-0 median to its later-step median.
  - Over all 16 channels: PB +0.08 to +0.10 SD; PRMB -0.49 SD (a boost).
  - Over the trio only: PB +0.19 to +0.25 SD, giving 162-176 step-0 first flags; PRMB +0.14 SD, giving 81, which is
    Step 534's own count.
- **Options.**
  - (a) Keep §3 as written.
  - (b) Penalty only: max(delta, 0).
  - (c) Trio-only column centering. This is Step 534's step-0 entry without the other nine buckets. It singles out
    three channels, and it would be chosen after Step 535.
- **Disclosure.** Each option is chosen knowing Step 535's sweep.

**2. The PB consensus is the four-group partition, whose dev F1 is already known.**
- **PB.** The consensus is 0,1,3,4,5 | 2,11,12 | 6,7,8,9,10 | 13,14,15.
  - It matches 75.5% of 200 resamples.
  - The nearest co-assignment to 0.5 is 0.755.
  - Its dev F1 with these columns is already known: 43.18, -0.46 against SynCal. S1's PB result is therefore known in
    advance, and C's PB effect rests on the step-0 term.
- **PRMB.** The consensus is SynCal's own partition (93% of resamples). There, S1 equals R1 and C equals S2, so the PRMB
  contrast measures the step-0 term alone.

## Freeze and scoring order (Stage B)

1. Fit every arm label-free. Write `FROZEN_<bench>_dev.npz` (flags and scores of every arm) and `FREEZE.json` (hashes
   of the code, inputs and frozen arrays, plus the fitted partitions, weights and deltas). No label array is loaded in
   this step.
2. Score once from the frozen arrays. No arm, constant or endpoint changes after step 1.

## Scope

- **Data.** Dev side only: PB 1,695 answers (12,703 steps) in 1,423 question groups, PRMB 3,499 answers (47,593
  steps) in 354 question groups. These data were already inspected, so this is development evidence only.
- **Test side.** The test side stays closed. A frozen candidate goes to untouched confirmation data only by Omri's
  decision.
