# C4.U on telemetry only, against TELE16 (2026-11-08)

Written BEFORE any run. The comparison rule below is fixed before any result is seen.

## Question (Omri, 2026-11-08)

What happens when our algorithm runs on TELE16's data: no PRM columns, only the 16 telemetry channels of the
model's own forward pass, but with every C4.U stage, from the new handling of the raw features to the final step
flags? Does it also improve over TELE16?

Omri, same day: the representation is **R1, not R0**.

## Scope

- **PRMBench only, 4 cells** (Qwen-7B / Qwen-72B / PURE / RLHFlow). On PRMBench the 16 channels come from each PRM
  model's own teacher-forced forward pass (`auto_raw_plus_z_bundle/FEATURES.md`), so each cell has its own telemetry.
  The PRM's reward is not used anywhere.
- **Socratic is not run.** R1 needs the per-step raw channel values, which are not on this Mac
  (`c4u_external_v1/REQUEST_R1_INPUTS.md`). Omri asked for R1, so there is no R0 substitute. The same script runs
  Socratic once the raw files arrive.

## The new arm: C4U-T16 (telemetry-only adaptation, a new id; the frozen C4.U is not changed)

Inputs: the 16 R1 telemetry columns, i.e. columns 2-17 of C4.U's PRMBench input
(answer-z of the global rank→normal of each raw channel; `rr_common.build_R1`). Columns 0 (zPRM) and 1 (raw PRM p)
are dropped.

Every C4.U step that refers to the PRM has to change. These are the only changes:

1. **Inputs:** 16 columns instead of 18 (no zPRM, no raw PRM).
2. **Orientation of the L-SML score s:** by the mean of the 16 columns, instead of by zPRM. This is TELE16's own
   convention (`stage0_parity.refit_chain`, `S8.chain`); the stored channels are already risk-oriented by their
   declared sign (FEATURES.md).
3. **Votes:** every column gets the GAP vote after orienting it by sign corr(x, s). There is no absolute vote (that
   was raw PRM p > .5) and no exempt column (that was zPRM).
4. **C4 signs:** every column is oriented by sign corr(x, s); none is exempt.
5. **Sign of the cross-group fit (which side is "error").** C4.U anchors `spectral_binary` on the PRM group. Without
   a PRM, the sign is set by the standard Parisi 2014 / Jaffe 2015 assumption that most classifiers are better than
   random: u is oriented so that the majority of its entries are positive (on a tie, so that Σu > 0), and the
   largest positive entry is passed as the anchor. Recorded per cell: the number of positive entries, and whether
   the rule agrees with "the group of largest |u|".
6. **Failure:** fewer than 3 groups raises RecipeFailure, with no fallback (C4.U's second condition, "no group
   holding the PRM", does not exist here).

Unchanged from the frozen C4.U: the L-SML partition (`rr_common.lsml` = `S8.fit`, guarded defaults); Parisi |u|
weights inside groups of ≥ 3 and equal weights in pairs and singletons; group score Σ w x, standardized; group vote
+1 if Σ w v > 0 (tie = no error); `spectral_binary`; the naive-Bayes posterior with prevalence clipped to
[.01, .99]; rank Σ lw_k score_k with lw = ½(logit ψ + logit η); count round(Σ posterior) per answer, min 0; top-k.

**Code check (asserted every run):** the same function with the PRM rules switched back on (s anchored on column 0,
column 0 exempt, absolute vote on column 1, cross anchor = PRM group) reproduces the frozen `c4u()` rank and flags bit
for bit on the 18-column input, and its PRMScore equals `FROZEN_C4U.json`.

## Arms

| arm | inputs | fusion | flags |
|---|---|---|---|
| **TELE16** (historical reference) | stored N16 channels (R0) | L-SML | GAP |
| **TELE16-R1** | R1 channels | L-SML | GAP |
| **C4U-T16** | R1 channels | all C4.U stages | count round(Σ posterior), top-k |
| C4U-T16 rank + GAP (decomposition only) | R1 channels | C4U-T16's rank | GAP |

- TELE16 is asserted equal to the `TELE16+GAP` PRMScore of `review_after_stage4/papers_cmp/out/RESULTS.json`
  (< 1e-6), as in Step 513.
- Context rows, not new arms: the frozen C4.U (with PRM) and AUTO+GAP, read from `FROZEN_C4U.json` and papers_cmp,
  and refit in the bootstrap below so that their differences are paired.
- The decomposition row is a readout to separate ranking from counting. Nothing is chosen from it.

## Contrasts

- **Primary: C4U-T16 − TELE16**, official PRMScore, with within-AUC beside it.
- **Secondary:** TELE16-R1 − TELE16 (the representation alone); C4U-T16 − TELE16-R1 (the C4.U stages on the same
  inputs); C4U-T16 − C4.U (what dropping the PRM costs; context).

## Statistics

- **Fixed-fit CI:** paired bootstrap over `E.boot_weights(c)`, 2,000 draws grouped by `c.groups`.
- **Refit CI:** rows 1..1000 of the same draws; every arm is refit on each materialized draw, as in Step 513
  (`refit_bootstrap/run.py`: `resample_index`, `draw_stats`). As there, the global transforms that precede the
  per-answer z (the rank→normal map of R1, the global standardization of raw PRM p) are not refit.
- **Reading rule, fixed now:** a difference is a significant gain if its refit 95% CI lies entirely above 0, a
  significant loss if entirely below 0, and inconclusive otherwise. No multiplicity correction (declared). Each cell
  is reported separately; the 4 PRMs score the same answers, so they are correlated evidence, not 4 replications.
- Nothing is adopted or frozen from this run. The answer goes to Omri.

## Diagnostics

- Label-free: K and the groups, C4 signs, the cross-sign rule (positive entries of u; agreement with largest |u|),
  estimated prevalence, lw per group, refit stability (K, adjusted Rand index against the full-data partition).
- Labelled (scoring only, never selecting): true prevalence .158, flags per true error, share of answers with zero
  flags.

## Status of the evidence

Development data. All 4 PRMBench cells have been inspected repeatedly in Steps 495-515.
