# C4.U on Hard2Verify and in the PRISM / CROP protocols: pre-declared protocol (draft 2026-11-07)

**Approved by Omri on 2026-11-08 ("Approve, keep the name").** Section 10.1 is settled: the recipe id stays
`C4U-parisi-within-jaffe-cross-v1`, and RECIPE.md gets a dated note that R1 is the representation on every
benchmark. The note is added once the R1 input gates pass. Sections 10.2–10.4 are approved as written.

**Amendment 1 (2026-11-08, written before any C4.U number was computed): the TELE16 reference on Hard2Verify.**
- **What was found.** `neighbor_readout_v1/RESULTS.csv` (GAP, reference) scored Hard2Verify on every answer each
  PRM scored (181 / 181 / 182 / 200), not on the 177. Its `count_mae × n` gives integers only for those n.
- **Recomputed from the stored TELE_N16 score:**
  - on all scored answers it matches the reference exactly: official 46.953071 / 45.916189 / 38.841421 / 37.533173;
  - on the 177 it gives 46.708283 / 45.368683 / 38.194607 / 35.358174;
  - its 177-answer within-AUC (.560976 / .562394 / .479647 / .499918) equals the `TELE_N16_Q80` within-AUC in
    `refs/hard2verify_common_177_RESULTS.csv`. That file is the 177-answer reference.
- **Change to gate 8.5.** TELE16+GAP is checked against `neighbor_readout_v1` on that reference's own answer set (all
  scored), and its 177-answer within-AUC against the 177-answer refs file. Both to < 1e-6.
- **Unchanged:** the evaluation set stays the 177 for every row. This changes how one reference is checked, not
  which answers are scored. Any other reference that disagrees still stops the run.

**Status of the original draft: written before any run.** Omri asked on 2026-11-07, in the "Rigorous Recipe
experiment review" session: "hard2verify? הייתי רוצה גם להשוות מול הפרוטוקולים של prism וcrop". This protocol
takes effect only after Omri approves it. After approval, a change to anything below needs a dated amendment
written before the affected numbers are computed.

**Revision 2 (2026-11-07, before any run): R1 everywhere.** Omri rejected R0 for Hard2Verify: "הפרוטוקול שדרוש לנו
הוא r1, זה מה שאיבחנו כמוצלח ... r0 נידון לכישלון מראש".
- **What changed from revision 1** (commit e4517081): R1 replaces R0 on Hard2Verify and on Socratic.
- **Status: the run waits for raw step values.** R1 needs per-step channel values before any normalization, and this
  Mac does not have them for either benchmark. The request for them is in `REQUEST_R1_INPUTS.md`.

The method is the frozen recipe `C4U-parisi-within-jaffe-cross-v1` (`frozen_c4u/RECIPE.md`), called through
`frozen_c4u/c4u.py:c4u(c, X, ab)`, with no change. No new inference, no GPU; everything runs on stored scores.

## 1. What this is, and what it is not

- **Hard2Verify is an external development check, not untouched confirmation.**
  - Hard2Verify is already exposed: Research_Directions.md lists it among the exposed sets.
  - Earlier scoring on it:
    - AUTO and CHAIN in `results/prm_boost_math_rigor_v1/stage8/AUTO_FORCEDK_RESULTS.json`;
    - the PRM and fused arms under Q80 / native rules in `prm_boost_collection_v1/refs/hard2verify_common_177_RESULTS.csv`;
    - TELE16 under GAP in `neighbor_readout_v1/RESULTS.csv`.
  - **Where the stored scores come from.** They name `full_<prm>_hard2verify` jobs under `prm_boost_external_v1` as
    their bank path (`SCORES_<prm>.json`, files dated 2026-10-21). That directory's README still says Hard2Verify was
    not run; the README is out of date on this point.
  - Untouched confirmation remains open. MedPRMBench was earmarked and would need cluster inference, which this
    line is not authorized to use.
- **PRISM and CROP.** On PRMBench both run verbatim, as in
  `review_after_stage4/papers_cmp/compute.py`. On Socratic and Hard2Verify they are adaptations (Section 5),
  labelled as such.
  - **Access:** both protocols choose a global threshold with labels (PRISM: a target TPR; CROP: conformal
    calibration on labelled answers). Their rows are a separate panel with labelled access, never compared with our
    label-free rule as if the access were equal.
- **No reading below can change the frozen recipe.** A loss is reported as a loss, with NEGATIVE_RESULT.md where it
  applies.

## 2. Cells and data

| benchmark | PRMs | representation | fit set | evaluation set | bootstrap groups |
|---|---|---|---|---|---|
| PRMBench | Qwen-7B, Qwen-72B, PURE, RLHFlow | R1 (frozen) | the cell (6,969 answers) | all 6,969 | `c.groups`, as in Steps 495-513 |
| Socratic | same 4 | **R1** (revision 2; the frozen R0 numbers stay as a record) | the cell (2,995) | all 2,995 | source, as in `within_group_sml/run.py:load` |
| Hard2Verify | same 4 | **R1** (revision 2) | every answer the PRM scored: 181 / 181 / 182 / 200 | the fixed 177-answer common set | **problem** (79 problems in the 177) |

- **Math-Shepherd is excluded**, as in the line since 2026-10-26.
- **R1 on every benchmark (Omri, revision 2).** R1 is the representation stage 1 chose, and the one PRMBench's frozen
  numbers use. Its 18 columns:
  - zp = answer-z of the PRM arm;
  - the PRM error probability, standardized over the cell, with the absolute vote p > .5 (`PRMPROB` on the external
    benchmarks, as in R0);
  - the 16 N16 channels, each first mapped to a global rank→normal score over all steps of the cell, then answer-z.

  The mapping is `rank_gauss` of the CAT34 bundle's `code/auto_raw_plus_z.py`, the code that produced PRMBench's
  channels. Digit channels are ranked over their active steps only and are 0 elsewhere, as on PRMBench.
- **Why R1 cannot be built from what is on this Mac.**
  - The stored external channels (`SCORES_<prm>_CHANNELS.npz`, Socratic and Hard2Verify) are already answer-z. Checked
    2026-11-07: every answer has mean 0 and sd 1 in every channel.
  - The global rank needs the values before that normalization.
  - Those values are the bank files that the stored scores name as their source:
    `$SHARED/results/prm_boost_external_v1/full_<prm>_<bench>/bank_v2/FEATURES.npz` and `REWARDS.npz` on AIRCC.
  - They are requested in `REQUEST_R1_INPUTS.md`.
- **External input builder.** It is the Socratic branch of `within_group_sml/run.py:load`, with three changes:
  - the 16 channel columns are R1's, built from the received FEATURES.npz;
  - on Hard2Verify, the evaluation mask `K.eval_rows(c, 'hard2verify')`, the 177 answers;
  - on Hard2Verify, the problem groups.

  Parity gates for the inputs (Section 8):
  - **Same R1 transform as PRMBench:** run on PRMBench's `raw17`, the builder reproduces `rr_common.build_R1`'s X.
  - **Same data as the stored scores:** the answer-z of the received raw channels equals the stored
    `channels__N16`. Digit channels are compared with the masked sd.
- **Problem groups on Hard2Verify.**
  - Group = the uid without its model suffix, matched by `-(claude-sonnet-4|gemini-2\.5-pro|GPT-5)$`.
  - It must match all 200 uids (asserted). That gives 80 problems; the 177-answer set covers 79 of them.
  - Stage 8 bootstrapped by answer. Problem groups are more conservative because up to 3 models answered the same
    problem.
- **Why 177 answers.** The 177 common answers are the intersection over the 5 collection PRMs, Math-Shepherd included.
  They are kept for parity with the stored references; the intersection over the 4 PRMs used here would be 181.
- **Fit set.** The fit uses every answer the PRM scored, as in Stage 8 and as the frozen recipe prescribes. Scoring
  uses only the 177.

## 3. Methods: one row each, on every benchmark

| row | definition | source of the code |
|---|---|---|
| **C4.U** | the frozen recipe | `frozen_c4u/c4u.py` |
| C10 | `lit_within/run.py:method(c, X, ab, flip=True, wmode='EQ')` (= C10_0) | parity vs papers_cmp C10 |
| AUTO+GAP | `S8.auto(N16, zp)`, GAP flags | as papers_cmp / Stage 8 |
| TELE16+GAP | stored `TELE_N16` score, GAP flags | as papers_cmp |
| PRM native | the PRM's own rule (`native_flag`) | as papers_cmp |
| **PRM+GAP** (mandatory) | the PRM under the GAP rule, at the better of its two scales | `collection_competitors.best_scale` |

- **PRM+GAP is mandatory on every benchmark.** On Socratic it is above C10 on Qwen-72B (71.72 vs 60.14) and on PURE
  (70.59 vs 67.38) (papers_cmp/out/RESULTS.json).
- **PRM+GAP's scale is chosen with labels** (the better official score of two scales). This favours the comparator,
  and it is reported that way.

## 4. Metrics

**All benchmarks:**
- **Within-AUC:** mean per-answer AUC over answers with both classes, included steps.
- **TPR and TNR** of the label-free flags. Positive = valid step, as in PRISM Table 2.
- **Flags per error, and the number of answers with zero flags.**

**Per benchmark:**
- **PRMBench:**
  - official PRMScore, through the official evaluator;
  - PRISM Table 7 categories (official per-class PRMScore).
- **Socratic:**
  - official metric ×100: ½(F1 of valid + F1 of error);
  - the subtype and pattern breakdown of papers_cmp.
- **Hard2Verify:**
  - **Primary:** the official step-level metric ×100, the harmonic mean of TPR and TNR over the included steps of
    the 177 answers. It is `E.official_from_counts(·, 'hard2verify')`, the metric of Stage 8 and the collection.
  - **Secondary, for reading across benchmarks:** the PRMScore form ½(F1 valid + F1 error) ×100 on the same counts.

## 5. Paper protocols (labelled access, separate panel)

Code: the functions `prism_matched`, `crop_rows`, `ares_rows` and `slider_rows` of
`review_after_stage4/papers_cmp/compute.py`, called unchanged on PRMBench. Arms in the panel: C4.U, C10, AUTO,
TELE_N16, and the PRM (its native risk, plus its best scale where the function uses it).
- **Which score is thresholded.** The PRM is thresholded on its own risk. Fused arms are thresholded on their answer-z
  (`thr_score`). For C4.U that is the answer-z of its rank.

| protocol | PRMBench (verbatim) | Socratic (adapted) | Hard2Verify (adapted) |
|---|---|---|---|
| **PRISM matched-TPR** | global threshold on the 701-point grid of quantiles .60-.95 that brings TPR closest to 87.30; report FPR and PRMScore there | same grid and target; report FPR and the official metric | same |
| **CROP** (conformal clean prefix) | alpha .05; the 5,000 non-"correct" traces in hub order; CROP's label rule; `split_traces` 60/20/20 stratified by has-error; seeds 2806-2815 (10); report kept % and contamination % | all 2,995 answers; label = included erroneous step; first error = first such step; same split function and alpha; **seeds 2806-2905 (100)** | the 177 answers; same rule; **seeds 2806-2905 (100)** |
| ARES (5-fold threshold, macro F1) | verbatim, reported | not run (PRMBench-specific) | not run |
| SLIDER (redundancy class) | verbatim, reported | not run (PRMBench class) | not run |

- **Reaching the TPR target (adapted benchmarks).** If no grid point gets TPR within 2 points of 87.30, the row is
  marked "not matched", with the TPR it reached. Error prevalence differs from PRMBench, so this can happen.
- **CROP on Hard2Verify is thin.**
  - With about 35 calibration answers, alpha .05 allows no calibration violation at all ((1 + L) / 36 ≤ .05 forces
    L = 0).
  - Expect short kept prefixes. Seeds where no threshold meets the bound fall back to the grid minimum, as in the
    code.
  - **Reported per seed set:** mean and sd over seeds, the share of seeds where the bound was met, and the paired
    difference to each comparator on the same seeds. The share of seeds where C4.U keeps more is given beside it.
  - Splits are by answer, as in CROP. Two answers to the same problem can land in calibration and test (declared).
- **PRMBench context.** PRISM's published operating point on Qwen-PRM-7B (TPR 87.30, FPR 47.13, PRMScore 68.00;
  PRISM T2) and the CROP paper's T6 rows are shown as published context. They are not reproduced here.

## 6. Uncertainty

**Paired, source-grouped bootstrap, the same draws for all rows in a cell:**
- **Draws:** `E.boot_weights(c)`, 2,000 draws.
  - Seeds: PRMBench 20261013; Socratic and Hard2Verify 20261018.
  - On Hard2Verify, `c.groups` is set to the problem groups before the weights are drawn.
- **Hard2Verify, primary CIs: refit bootstrap.** Rows 1..1,000 of those draws. Each draw materializes the cell and
  refits C4.U, C10, AUTO and TELE16 (TELE16 = `S8.fit(N16)`, parity with the stored arm to 1e-6). This is the
  machinery of `refit_bootstrap/run.py`. The PRM rows need no refit. Fixed-fit CIs are reported beside.
- **PRMBench, refit CIs:**
  - C4.U vs C10, AUTO and TELE16: taken from Step 513 (`refit_bootstrap/RESULTS.json`).
  - C4.U vs PRM native and vs PRM+GAP: built from the Step-513 per-draw C4.U scores (`refit_bootstrap/cells/*.npz`),
    with the PRM rows scored on the same draw rows.
- **Socratic, refit CIs (revision 2).** Step 513 refit Socratic on R0, so Socratic is refit again on R1 with the same
  machinery: rows 1..1,000 of the same draws, and C4.U, C10, AUTO and TELE16 refit.
- **Contrasts:** C4.U minus each of C10, AUTO+GAP, TELE16+GAP, PRM native and PRM+GAP, on the official metric and on
  within-AUC. No multiplicity correction (declared).

## 7. Readings, fixed before the run (none changes the recipe)

1. **Transfer to Hard2Verify.** Per PRM, C4.U minus AUTO+GAP and minus TELE16+GAP (refit CI). Reported as counts of
   cells with the CI above 0, including 0, and below 0.
2. **Against the PRM.** C4.U minus PRM+GAP and minus PRM native, on all 12 cells (4 PRMs × 3 benchmarks). Reported the
   same way, and per benchmark.
3. **Paper protocols on PRMBench.**
   - At matched TPR 87.30, C4.U's FPR and PRMScore against the same protocol on C10 / AUTO / TELE_N16 / PRM, and
     beside PRISM's published operating point (context only).
   - CROP kept % at alpha .05 against the same arms.
4. **Paper protocols outside PRMBench (adapted).** The same comparisons, labelled "adapted protocol".

**Expectation written before the run** (from `prm_boost_collection_v1/refs/hard2verify_common_177_RESULTS.csv`; it is
not a gate):
- **The telemetry is near chance on Hard2Verify:** TELE_N16 within-AUC is .48-.56.
- **The PRM ranks well in two cells and is inverted in one.** PRM within-AUC (Qwen-7B / Qwen-72B / PURE / RLHFlow):
  .64 / .51 / .76 / **.18**.
  - C4.U anchors on the PRM column, so it is expected to inherit RLHFlow's inversion.
  - On Qwen-7B and PURE, its within-AUC is expected to trail the PRM's.
- **The PRM's native threshold is weak there:** official metric .16 / .31 / .53 / .06.
  - So C4.U may beat PRM native on the official metric without beating the PRM.
  - PRM+GAP is the comparator that matters.
- Whether C4.U beats AUTO and TELE16 on Hard2Verify is open.

## 8. Parity gates: a failure stops the run before any C4.U number is read

1. `frozen_c4u/freeze.py` check PASS (8 cells, 49 code files) at the start of the run.
2. **PRMBench.**
   - C4.U PRMScore and within-AUC equal `FROZEN_C4U.json` to < 1e-9.
   - C10, AUTO+GAP, TELE16+GAP, PRM native and PRM+GAP equal `papers_cmp/out/RESULTS.json`: overall to < 1e-6, and
     categories to < 1e-6.
   - The PRISM, CROP, ARES and SLIDER rows of C10, AUTO, TELE_N16 and the PRM equal papers_cmp's to < 1e-6. This shows
     the protocol code is unchanged.
3. **R1 inputs (revision 2).**
   - On PRMBench, the R1 builder fed with the bundle's `raw17` reproduces `rr_common.build_R1`'s X: column 1 exactly,
     the channel columns to < 1e-12.
   - For each of the 8 external cells, the received files:
     - match their SHA256SUMS;
     - have the uids and non-empty step layout of the stored `SCORES_<prm>.npz`;
     - give an answer-z that equals the stored `channels__N16` to < 1e-6 (digit channels with the masked sd).
   - The received rewards give the stored `PRMPROB` to < 1e-6.
   - Any mismatch stops the run before an R1 input is fitted.
4. **Socratic.**
   - AUTO+GAP, TELE16+GAP, PRM native and PRM+GAP do not depend on the representation; they equal papers_cmp to < 1e-6.
   - C4.U and C10 on R1 have no stored reference. Their R0 values stay in `FROZEN_C4U.json` and papers_cmp as the
     record, and are shown beside them.
5. **Hard2Verify.**
   - The problem-group regex matches all 200 uids.
   - 177 evaluation answers covering 79 problems.
   - AUTO+GAP official metric and within-AUC equal Stage 8 `auto` to < 1e-6.
   - TELE16+GAP official metric equals `neighbor_readout_v1/RESULTS.csv` (GAP, reference) to < 1e-6.
   - PRM native equals the `PRM_native` row of `refs/hard2verify_common_177_RESULTS.csv` to < 1e-6.
   - TELE16 refit (`S8.fit(N16)`) equals the stored `TELE_N16` to < 1e-6.
   - If a stored reference turns out to use a different answer set, the run stops and reports it. It is not
     silently re-based.
6. **Record.** The R1 inputs and C4.U's flags and rank on Socratic and Hard2Verify are hashed into this experiment's
   RESULTS.json.
   `FROZEN_C4U.json` is not modified.

## 9. Outputs and runtime

- **Directory:** `results/rigorous_recipe_v1/c4u_external_v1/`.
- **Files:**
  - this PROTOCOL.md, committed before the run;
  - run.py, run.log, RESULTS.json, PARITY.json;
  - TABLES.md (in the papers_cmp format, plus Hard2Verify);
  - charts;
  - SUMMARY_HE.md;
  - NEGATIVE_RESULT.md where it applies.
- **Labels** are used only to score, and inside the labelled-access protocols of Section 5. The gold labels stay on
  this machine.
- **Runtime estimate (CPU, local):**
  - papers_cmp took 114 s for 8 cells;
  - the Hard2Verify refit bootstrap is 4 cells × 1,000 draws on about 200 answers, a few minutes;
  - the Socratic refit bootstrap on R1 takes as long as Step 513's Socratic half;
  - 100 CROP seeds on Socratic, a few minutes.

## 10. Choices declared here that Omri may change before approval

1. **Decided by Omri (revision 2): R1 on Hard2Verify and Socratic.** Still open is how the recipe id records it.
   - RECIPE.md step 1 names R0 for Socratic, because the raw values were missing when it was frozen. The algorithm
     (`c4u.py`) does not change.
   - **Recommended:** R1 is the recipe's representation on every benchmark, since stage 1 chose it. Keep the id, add a
     dated note to RECIPE.md once the R1 inputs pass their gates, and keep the Socratic R0 numbers as a record.
   - **Alternative:** the freeze rule read strictly (an input change gets a new id), so a new id for "C4.U on R1
     everywhere".
2. **The 177-answer set**, rather than the 4-PRM intersection of 181.
3. **The adaptations.** Running PRISM matched-TPR and CROP on Socratic and Hard2Verify at all (adapted), with 100 seeds
   there instead of 10.
4. **Refit CIs as primary on Hard2Verify.**
