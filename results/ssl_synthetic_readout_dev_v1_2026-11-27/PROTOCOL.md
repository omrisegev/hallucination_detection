# Synthetic readout calibration with signal-preservation guards

Recipe ID: ssl-synthetic-readout-dev-v1-2026-11-27. Authorized by Omri.
Original 16-feature two-head frozen method is never modified. CPU/dev only.

## Data and feasible scope

Use local original-dev step tables and existing dev-only V3/V4 tables/sidecars.
Per-step sorted top48 and exact top10/mean/median/p90 support changing all eleven
token readouts without inference. Five step channels remain exactly as stored.
In particular EMA16/top3 of realized_drv is NOT optimized: ordered synthetic
traces are not locally present and expected V3 run directories inspected on
Drive contain manifests only. This experiment does not claim joint calibration
of the three surprise-derived features. Preserve original signs.

Candidates, in deterministic tie order: top10, top3, top5, top20, top40,
top10_drop1 (ranks 2..min(10,n), singleton fallback), mean, median, p90.
Keep original readout/empty-step handling, prefix realized_z restandardization,
head1 within-answer z and head2 real-dev-fitted RankGauss. No additional global
or subset feature standardization before archived L-SML. Both heads are refit
exactly as in the original recipe, head2 globally aligned to head1. The mean
control uses exactly the same two matrices, candidate rule and calibration.

## Group partition and label isolation

Partition real-dev QUESTION GROUPS deterministically 40/20/20/20 into fit,
validation, tau-calibration and evaluation, using seed20261127 and SHA256
ordering, stratifying PB by group domain composition. All twins/donors in a
group share its side. Readout fitting/validation and tau selection exclude
evaluation-group synthetic pairs. Retain the original transductive access:
normalization reference and fusion weights use all REAL dev feature rows,
without correctness labels, for every comparator. Thus this is held-out SSL
calibration, not a wholly inductive model or untouched confirmation test.

Use actual token lengths to retain only pairs with corrupted/original injected-
step ntok ratio in [.8,1.25], both positive, for ALL synthetic selection and
matched tau calibration. Prefixes still have the same step count. Require at
least20 pairs per V3/V4 family in fit and validation; if this availability check
fails, STOP rather than weaken it. Record counts by family/fold/domain.

Phase1 reads only explicit feature/identity fields, never real labels. Freeze
selected readouts, weights, thresholds, all prediction arrays and hashes BEFORE
phase2 opens dev correctness labels. No real F1/PRMScore selects any parameter.

## Readout selection: nuisance reduction subject to retained response

For each candidate token channel and head, measure nuisance J as weighted OLS
R2 predicting that head's feature ranks from relative position, position^2,
log(1+ntok), log(1+ntok)^2, and their linear interaction. Include an intercept.
Weights give each real question group equal total mass, each answer equal mass
within its group and each step equal mass within its answer. Average the two
heads' R2 values. Fit-side REAL steps choose the candidate; validation-side REAL
steps test whether the reduction persists. This is nuisance association, not
conditional independence given real correctness. Never minimize inter-feature
correlation as a standalone objective.

Synthetic response uses the injected step in the original/corrupted PREFIXES.
For each head and error family, fix response polarity from top10's FIT paired
win rate (>=.5 => +1, otherwise -1). This polarity is ONLY for the preservation
guard: it does not flip deployed feature signs. Give source question groups
equal weight within each family. Record the signed paired win rate and mean
signed score change divided by real-reference feature SD. These are paired
response statistics, not unpaired classification AUROC.

A candidate passes FIT guards in every head/family if win rate is at least
top10 minus .02 and standardized mean change is at least .8*baseline when
baseline positive (otherwise at least baseline minus .02). Among passing
candidates pick minimum fit J; ties preserve roster order. Require >=10%
relative fit-J reduction. Test ONLY this winner on validation: require >=5%
relative J reduction and the same response guards. Otherwise revert channel
to top10; do not try second choices on validation. Five step channels fixed.

Fit the combined chosen bank with archived L-SML. On validation pairs require
both fused heads' paired responses to meet the same guards against top10
(polarity fixed from top10 FIT responses). Also require the best synthetic
official endpoint over the standard threshold grid to be >=top10 minus1 point.
If joint guards fail, globally revert the learned bank to top10. This explicit
negative outcome is permitted. No later repair based on real outcomes.

## Thresholds, baselines and evaluation

Same standard synthetic rule: tau candidates are (1-beta) quantiles of head2
scores at GAP-flagged pseudo-original prefix steps, beta0:.01:1; beta1 opens all.
Evaluate complete twins using pseudo-clean original and pseudo-error at k in
corrupted; maximize official PB F1 / PRMScore, ties largest beta. These synthetic
labels are noisy because originals are not verified clean and edits need not
always create mathematical errors. Tau uses ONLY calibration-fold eligible
pairs, for every matched comparator.

Methods: frozen current flags (historical context, original all-pair tau);
top10 L-SML with matched calibration; selected-bank L-SML with matched calibration;
top10 arithmetic mean with matched calibration; selected-bank arithmetic mean
with matched calibration. This is one learned readout rule plus necessary
matched ablations, not a family selected using real labels.

Primary quality contrasts: selected vs top10 within each fusion, and L-SML vs
mean within each bank, on EVALUATION-GROUP real dev answers. Report the same
contrasts on full dev as secondary/descriptive. Use official macro-subset PB F1
and pooled PRMScore, 2000 paired question-group bootstrap draws, conditional on
all fitted parameters. Include first-error accuracy/clean accuracy, PRM recall/
false flags, accepted readouts, nuisance reduction, per-family preservation,
coverage and fit runtime. No candidate is promoted merely for lower J.

Success: preserved synthetic response and lower nuisance on held-out validation,
with improved paired real held-out quality on BOTH benchmarks. Spanning-zero
intervals are inconclusive; no positive conclusion by choosing one benchmark.
No new test evaluation, GPU job, extra model inference, package install or git
mutation. Original source/input hashes must remain unchanged.

Checks: complete local schema/provenance; exact top10 raw matrices, synthetic
pair order/values, original weights/flags/tau parity; no group crossing folds;
minimum family counts; phase1 freeze; independent metric/guard verification.

## Executable clarifications after independent pre-freeze review

- Hash input is UTF-8 `20261127|<benchmark>|<canonical group string>`. Within
  each stratum sort by SHA256 hex; slice at floor(.4n),floor(.6n),floor(.8n).
  A PB group stratum is its sorted unique domain strings joined with `+`;
  PRMB uses one stratum. Save the realized mapping and label-free field allowlist.
- Ranks for nuisance are ordinary average midranks separately within the real
  FIT or validation step population for each feature/head. Weighted R2 is
  1-SSE/SST around the weighted response mean; nuisance OLS is refit separately
  in each fold. J is the average over heads, not a causal estimand or a
  cross-validated prediction R2. Relative position is zero for singleton answers.
  Covariates are r,r^2,l,l^2,r*l with l=log(1+ntok), plus intercept.
  Constant responses have J=0. If baseline J<1e-8 keep top10. Fit-J ties within
  1e-12 retain roster order. Nonfinite guards/losses STOP.
- For each candidate/head/family, delta is the corrupted minus original PREFIX
  injected-step value divided by that candidate/head feature's all-real-dev SD
  (SD<=1e-12 uses1). Signed win is weighted mean of 1[polarity*delta>0]
  plus half ties; signed effect is weighted mean polarity*delta. Baseline is
  standardized by its own SD. Fused guards use the identical definitions with
  real fused-score SD and their own top10 FIT polarities. No deployed sign flips.
- The combined validation endpoint guard compares L-SML selected vs L-SML top10,
  each with its own profiled validation-grid optimum. Those thresholds are
  discarded. The tolerance is1 point on the0-100 scale. Deployed thresholds
  are fitted only on calibration-fold pairs. Threshold/profile official metrics
  POOL eligible V3 and V4 pairs at their empirical proportions; preservation
  guards assess each family separately with equal source-question mass.
- Mean head scores are arithmetic means of all16 original-sign input columns;
  align head2 to head1 by real-dev correlation. For every bank fit RankGauss on
  all real dev rows (PRMB controls included), then apply it unchanged to twins.
  GAP is unchanged, final flags are GAP & (score2>tau), strict inequality.
  Beta1 means tau=-infinity. The mean uses the same selected bank; it is not
  independently optimized. No extra z-scoring is added before L-SML.
- Top-k averages min(k,n) finite stored values. Mean/median/p90 always use the
  stored all-token statistics. Top10 uses stored exact values for parity.
  Drop1 uses ranks2..min(10,n), singleton uses its sole token; existing empty-
  step fill is applied within the corresponding real answer or twin prefix.
- Require >=20 screened pairs for EACH family in EACH FIT/validation fold,
  >=10 calibration pairs per PB domain and >=10 validation pairs per PB domain.
  Report question-group counts and screening loss. Phase2 checks all four PB
  domain/error-clean cells are present in primary evaluation; it will not
  silently replace official macro F1 with a partial-subset score.
- Primary success contrast is selected L-SML minus matched top10 L-SML, improving
  BOTH official held-out evaluation-group endpoints with paired intervals above0.
  Mean and frozen-current contrasts are attribution/context, not alternative
  success criteria. AUC/nuisance improvement alone cannot meet this criterion.
- Evaluation generates2000 group-bootstrap draws, discards any draw lacking a
  required PB domain/class or PRM evaluated step class for ALL methods together,
  and reports retained draw count. Intervals remain conditional on readout,
  normalization, grouping/weights and calibration selections.
