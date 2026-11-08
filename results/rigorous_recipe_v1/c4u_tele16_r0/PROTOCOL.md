# C4.U on telemetry only, representation R0, against TELE16 (2026-11-08)

Written BEFORE any run. The comparison rule below is fixed before any result is seen.

## Question (Omri, 2026-11-08)

Step 516 (`../c4u_tele16/`) ran every C4.U stage on the 16 telemetry channels in representation R1 and found no
consistent gain over TELE16. In 3/4 cells, the R1 representation alone hurt TELE16 (TELE16-R1 − TELE16 = −1.36 /
−0.97 / −0.80, significant), while on the same R1 inputs the C4.U ranking beat L-SML. Omri confirmed that TELE16's own
telemetry was the intended input, and asked to run the **same C4.U stages on R0**.

## Scope

- **PRMBench only, the same 4 cells** (Qwen-7B / Qwen-72B / PURE / RLHFlow). The telemetry is each PRM model's own
  teacher-forced forward pass, as in TELE16. The PRM's reward is not used anywhere.
- **Socratic is still not run.** R0 inputs exist there, but Step 516 has no Socratic R1 arm to pair with, and the
  question is the R1-vs-R0 follow-up on the same cells. This is not a hidden choice: it can be added on Omri's request.

## The new arm: C4U-T16-R0 (a new id; the frozen C4.U and C4U-T16 are not changed)

**Inputs:** the 16 stored N16 channels (R0), exactly TELE16's input (`E.channels(c, 'N16')`, already per-answer z and
risk-oriented by their declared sign, FEATURES.md).

**Fusion:** `c4u_tele16/run.py:c4u_core(prm=False)` unchanged, which carries the Step 516 replacements for the
PRM-dependent steps:
- s oriented by the channel mean;
- GAP votes on every column after orienting it by sign corr(x, s), with no absolute and no exempt column;
- C4 signs from corr(x, s);
- cross-group sign by the majority rule (Parisi 2014 / Jaffe 2015);
- RecipeFailure if there are fewer than 3 groups, with no fallback.

**The L-SML fit is TELE16's own fit.** `S8.fit(Z16)` gives TELE16's score and partition. C4U-T16-R0 takes the same
partition and the same score, oriented by the channel mean; Step 516 asserted on the full data that both orientations
agree. Draws where they disagree are counted, not hidden. TELE16 and C4U-T16-R0 therefore differ only in the stages
after L-SML: C4 orientation, Parisi |u| group weights, the Jaffe cross-group fit, the posterior count and top-k.

## Arms (one change at a time)

| arm | inputs | fusion | flags |
|---|---|---|---|
| **TELE16** (reference) | R0 | L-SML | GAP |
| C4U-T16-R0 rank + GAP (decomposition) | R0 | C4.U stages, rank only | GAP |
| **C4U-T16-R0** | R0 | all C4.U stages | count round(Σ posterior), top-k |

**Paired context, not refit here.** Step 516's arms on the same draws are read from its `cells/*.npz`: C4U-T16 (R1),
the frozen C4.U with PRM, and AUTO+GAP. The pairing is valid only because the draws are the same. This is asserted:
the TELE16 PRMScore and within-AUC refit here must equal Step 516's stored TELE16 values on all 1,001 rows (< 1e-12),
and likewise the fixed-fit values on all 2,001 rows.

## Contrasts

- **Primary: C4U-T16-R0 − TELE16**, official PRMScore, with within-AUC beside it.
- **Secondary:**
  - C4U-T16-R0 rank+GAP − TELE16: the C4.U ranking alone.
  - C4U-T16-R0 − C4U-T16-R0 rank+GAP: the C4.U count alone.
  - C4U-T16-R0 − C4U-T16: R0 against R1 inside the C4.U stages.
  - C4U-T16-R0 − C4.U: what dropping the PRM costs (context).
  - C4U-T16-R0 − AUTO+GAP (context).

## Statistics

Same as Step 516:
- **Fixed-fit CI:** paired bootstrap over `E.boot_weights(c)`, 2,000 draws grouped by `c.groups`.
- **Refit CI:** rows 1..1000 of the same draws, with every new arm refit on each materialized draw
  (`refit_bootstrap/run.py`: `resample_index`, `draw_stats`).
- **Reading rule, fixed now:**
  - a significant gain if the refit 95% CI lies entirely above 0;
  - a significant loss if it lies entirely below 0;
  - inconclusive otherwise.
- No multiplicity correction (declared). The 4 cells are reported separately; they score the same answers, so they
  are correlated evidence, not 4 replications.
- Nothing is adopted or frozen from this run. The answer goes to Omri.

## Diagnostics

- **Label-free:**
  - K and the groups;
  - C4 signs;
  - the cross-sign rule: positive entries of u, and agreement with largest |u|;
  - estimated prevalence and lw per group;
  - refit stability: K, and the adjusted Rand index against the full-data partition;
  - draws where the col-0 and channel-mean orientations of s disagree.
- **Labelled** (scoring only, never selecting): true prevalence .158, flags per true error, and the share of answers
  with zero flags.

## Status of the evidence

Development data. All 4 PRMBench cells have been inspected repeatedly in Steps 495-516, including Step 516's R1
results, which motivated this run.
