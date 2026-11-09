# Handoff: GSP (frozen C4.U) and the count / "no error" work, 2026-11-04 to 2026-11-09

Branch `claude/rigorous-recipe-2026-11-04`, with the side session's branch `claude/gsp-processbench-rule-558372`
merged into it (merge 519c8da2). HISTORY Steps 495-529. Every number below is development evidence: these benchmarks
were inspected before, and no result here is an untouched confirmation.

## 1. In one paragraph

We rebuilt each step of the label-free fusion so that it follows the papers it comes from: Parisi 2014 inside groups,
Jaffe 2015 across groups, and L-SML (Jaffe 2016) for the grouping. The goal was to use the model's own estimates
(each group's sensitivity and specificity, and the error rate) to decide how many steps to flag in each answer. The
result is GSP, frozen as `C4U-parisi-within-jaffe-cross-v1`. Its **ranking** improved: it is above the previous
fusion (simple L-SML) on all 4 PRMs on PRMBench. Its **count** did not: the posterior count adds less than a point
over GAP, while the true count would add 4-5 points. It almost never says "no error", and outside PRMBench it
under-estimates the error rate. Seven later attempts at the count or at the "no error" decision (Steps 521-529) did
not give a consistent gain. The clearest lesson is that the answer-level decision ("does this answer have any error
at all?") is where the headroom is. Section 4 gives the numbers.

## 2. The method of record: GSP

- **Code:** `results/rigorous_recipe_v1/frozen_c4u/c4u.py` (`c4u(c, X, ab)`). `freeze.py` checks the hash and the
  outputs on 8 cells and refuses drift. **Do not edit; any change is a new recipe id.**
- **Spec:** `frozen_c4u/RECIPE.md`.
- **Step-by-step table with equations**, checked against the code and the papers:
  `results/rigorous_recipe_v1/email_2026-11-08/ALGORITHM_TABLE.md` (and the image `00_algorithm_table.png`).
- **Inputs (R1), 18 columns:**
  - z(logit p) within the answer;
  - the raw PRM p, standardized over the dataset;
  - 16 telemetry channels, each mapped to normal ranks over the dataset and then z-scored within the answer.
- **Pipeline:**
  - L-SML grouping on all 18 columns. The two PRM columns form their own group in 12 of 12 cells.
  - C4 orientation.
  - Parisi rank-one |u| weights inside each group (groups of 3 or more).
  - Group votes, then the Jaffe 2015 spectral estimate of psi, eta and pi, anchored on the PRM group.
  - Ranking weights lambda = (logit psi + logit eta) / 2.
  - Posterior q_t; count k = round(sum q).
- **Reference outputs for 12 cells (PRMBench, Socratic and Hard2Verify, 4 PRMs each):**
  `results/rigorous_recipe_v1/c4u_external_v1/FIXED.json`. Every later study gates parity against this file.
- **Self-contained runnable copy:** `results/rigorous_recipe_v1/c4u_standalone/` (`run_c4u.py`, `c4u_new.py`,
  `expected_results.json`). Its `data/` folder and `Archive.zip`, 625 MB together, are **untracked** and exist only
  in the old worktree `.worktrees/rigorous-recipe`.
- **Data:** `COLLECTION_DATA=/Users/osegev/Desktop/hd_collection_data`. Python:
  `/Users/osegev/Desktop/hallucination_detection/.venv/bin/python`.

## 3. Results that were reported (advisor email sent 2026-11-09)

Email: `results/rigorous_recipe_v1/email_2026-11-08/EMAIL_DRAFT.md`. This file is our last draft; the text Omri sent
differs slightly. Figures and `plot.py` are in the same folder.

**PRMBench, official PRMScore** (source: `04_prmbench_count.png`, produced by `plot.py`):

| PRM | PRM alone + GAP | simple L-SML + GAP | GSP (own count) | GSP ranking + true count (labels) |
|---|---|---|---|---|
| Qwen2.5-Math-PRM-7B | 68.01 | 70.40 | 71.44 | 75.86 |
| Qwen2.5-Math-PRM-72B | 69.49 | 71.09 | 72.58 | 77.73 |
| PURE-PRM-7B | 66.24 | 69.51 | 69.94 | 73.99 |
| RLHFlow-PRM-8B | 59.39 | 66.25 | 67.88 | 72.00 |

- **Within-answer AUC, GSP vs simple L-SML:** .840 / .853 / .818 / .790 vs .838 / .843 / .816 / .775
  (`03_inputs_vs_weights.png`, from `SPLIT_ABLATION.json`). The new inputs help with either set of weights. The
  weights from the papers help only on top of the new inputs.
- **PRISM comparison:** on Qwen-PRM-7B, GSP reaches 71.4 without labels against PRISM's published 68.0
  (`02_tpr_fpr.png`).
- **Bracha's LR (Steps 519-520):**
  - The LR trained on PRM800K is below both label-free fusions on PRMBench in 4 of 4 PRMs, and its FPR is higher in
    4 of 4.
  - An in-domain LR needs more than 50 labelled answers to pass GSP. With all ~3,100 labelled answers it is ahead
    by only 0.4-1.2.
- **Outside PRMBench:**
  - Hard2Verify: below AUTO+GAP in 4 of 4. The posterior count halves the error rate (.18 vs .40 true; Step 518).
  - Socratic: mixed.
  - ProcessBench: below the PRM alone in 3 of 4 (Step 521).

## 4. The count and the "no error" decision: what was tried and what it taught

| Step | Idea | Outcome | Lesson |
|---|---|---|---|
| 496 | One continuous latent-class posterior | The better-fitting latent class is not the error class | Continuous mixtures find another structure (e.g. answer level), not errors |
| 503-504 | Global thresholds per channel instead of GAP; fixed, label-free and self-supervised thresholds | All lose to GAP; the prevalence estimate follows the imposed vote rate (19 of 20 curves) | Error steps form no separate mode in any channel; on per-answer z the count is not identifiable |
| 508 | GAP on each group's continuous score | Overcounts; PRMScore falls in all PRMBench cells | Group votes improve, the count gets worse |
| 509-510 | Markov / HMM count inside the estimation | Count barely moves; ranking by q loses | Temporal structure does not fix the level |
| 511 | Global plug-in threshold (Lipton 2014) | Loses; posterior overconfident (the plug-in predicts 70-89, realized 39-74) | q is not calibrated |
| 522 | GAP that can flag nothing | On ProcessBench, "no error" goes from 0.0-0.3% to 31-38% of answers on the Qwen PRMs (true 34.7%), but still below the PRM alone in 4 of 4; the fixed-point variants lose 1-5 points on PRMBench | The forced flag is why GSP never says "no error"; removing it is not enough |
| 523 | Per-feature thresholds on un-normalized data (Qwen-7B) | Global features carry much more step information on ProcessBench (PRM step AUC .851 -> .954), little on PRMBench; no consistent gain | The un-normalized information is answer-level |
| 524 | Answer-level gate on ProcessBench | **Oracle gate + PRM first-crossing location: 81.8 / 84.9 / 64.0 / 41.6 vs PRM alone 72.9 / 78.2 / 52.6 / 29.2.** Oracle gate + GSP location is below the PRM. The label-free mixture gate opens on 93-98% of answers | **The gate is the headroom.** GSP's order finds the "most erroneous" step, not the first one |
| 525 | First-flag votes | F1 0.0-42.7, far below the PRM | The shape of GAP's votes carries no gate |
| 526-527 | PRM probability as prior + telemetry by EM | ProcessBench: realistic "no error" rate (33-44%), beats the PRM on PURE only. PRMBench: below GSP 4 of 4, overuses "no error" (22.9-37.6% vs true 13.4%). RLHFlow: the telemetry log-odds override the PRM | The telemetry weight needs a bound; the PRM prior can be drowned |
| 528 | PRM votes as pseudo-labels (Hui-Walter) for the count | 0 of 12 cells pass the label-free checks. Appendix: below GSP 4 of 4, above the PRM alone 4 of 4 on PRMBench; constant k=2 ties GSP on the Qwen PRMs | **The PRM and the telemetry err together given the true label**, so methods that need conditionally independent tests fail |
| 529 | PRM once as raw p; raw telemetry | Neither beats GSP on PRMBench | The current inputs stay |

Facts to keep straight:
- **PRMBench error-free answers:** 13.4% of all evaluated answers, but only 2.8% of the answers that have a scored
  step (Steps 527-528). The two figures use different denominators; both are correct.
- **PRMBench's built-in count** is close to k=2, and PRMScore rewards a tight count there.
- **ProcessBench:** 34.7% of answers are correct. It is the natural panel for the gate and for first-error F1.

## 5. Constraints carried forward

- **One PRM by one benchmark per cell.** No fits pooled across PRMs. Report per cell; no averages.
- **Label-free fitting.** Labels only for evaluation and diagnosis. The spectral estimator is preferred over DS-EM.
  No fixed-weight averaging of PRM and telemetry.
- **GSP stays frozen.** A new idea gets a new recipe id and a parity gate against `c4u_external_v1/FIXED.json`.
- **Benchmarks.** PRMBench is primary. ProcessBench is the external evaluation (per Omri's 2026-11-09 email);
  Socratic and Hard2Verify are secondary.
- **Workflow.** Commit and tag at the end of every stage. HISTORY.md and PROGRESS.md use CRLF line endings.
- **Ask first.** Discuss the next direction with Omri before running anything.

## 6. Housekeeping

- `spectral_utils/fusion_utils.py` shows as modified in both worktrees, but the only change is CRLF vs LF line
  endings. It is not committed.
- Still untracked in `.worktrees/rigorous-recipe`:
  - `c4u_standalone/` (625 MB: data and zip);
  - `domfreq_replacement/inputs_three/code_ref/`;
  - `drop_unidentified_sign/chunks_refit/`.
- The side session's worktree `.claude/worktrees/gsp-processbench-rule-558372` still exists. Its branch is merged.
