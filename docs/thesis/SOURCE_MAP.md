# Source map

For every planned number, table and figure in `OUTLINE.md`: the file it comes from, and the key or line in that file.
Draft 1, 2026-12-04. Paths are relative to the repository root.
- **How it is used.** Scripts read these files and write `numbers.tex` and the figures (`WRITING_PLAN.md`). No number is
  typed by hand.
- **Halves.** "dev" and "test" are the halves of `SPLIT.json` (shared inputs, below).
- **Evidence grade.** Every row is development evidence. "Single look" marks the test results of 2026-11-19, which were
  declared in advance and read once at that time; the halves were read many times afterwards.
- **Internal ids** appear only on this page.

Each value below was checked against its file on 2026-12-04, by reading the key shown.

## Internal ids and their wording in the thesis

| internal id | wording in the thesis |
|---|---|
| `SynCal-corrected-simple-v1` | the method: one global score, one synthetic threshold |
| SynCal, Rule C (frozen 2026-11-19); arm `C` in the test JSON | the earlier version: the gap rule on both benchmarks, the uncorrected global score, its own synthetic threshold |
| `SynCal-corrected-global-cp-v1` (CGCP) | an alternative that adds a change point (secondary candidate) |
| GAP | the gap rule |
| head 1, head 2 | the within-answer score, the global score |
| trio | the three surprise channels |
| V3, V4 | the two synthetic changes: a number moved by ±1; a step taken from another answer to the same question |
| `ref_pihat` | the label-free prevalence gate |
| `ctx_true_pi` | the true-prevalence gate (oracle, context only) |
| C4.U | the frozen recipe that fuses telemetry with one PRM |

## Shared inputs

| what | file | note |
|---|---|---|
| Split and sizes per half | `results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/SPLIT.json` | key `counts`; group ids `pb_source_v2:*` |
| Step telemetry | `results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_{processbench,prmbench}_C.npz` | `stats` [S, 11, 4], `step5` [S, 5], `digit_active` [S, 3], `nonempty`, `offsets` |
| PRMBench labels of this line | `results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/prmbench_C_labels.json` | not opened in this session. Check the one-based error-step convention before writing 5.4 (`spectral_utils/prm_label_contract.py`) |
| The method | `results/syncal_simple_frozen_v1_2026-12-03/` | `RECIPE.md`, `simple.py`, `CALIBRATION.json`, `FROZEN_SIMPLE.json` |
| Its borrowed parameters | `results/syncal_cgcp_frozen_v1_2026-12-03/` | `PARAMS.json`, `PARAMS_<bench>.npz`, `recipe.py` |
| Drift check | `.venv/bin/python -B results/syncal_simple_frozen_v1_2026-12-03/freeze.py` | exits 1 on any change |

## Front matter and Chapter 1

| id | item | file | key or line |
|---|---|---|---|
| F1 | Registered title (cut off) | `docs/meetings/Mail history.md` | line 148 (proposal, 2026-02-17); line 168 (Amir: "The title sounds good", 2026-02-22) |
| F2 | The form appointing Amir (cut off) | `docs/meetings/Mail history.md` | line 143 (2026-02-16) |
| 1.1 | +3.26 (ProcessBench) and +0.12 (PRMBench), in Chapter 1's open point | see row A0 | |

## Chapter 2: papers

Status: **digested** (a digest and an extract in `papers/`); **PDF only** (the PDF is in `papers/` but has no digest or
extract); **explainer only** (a Hebrew note, no PDF); **missing** (no PDF in the repository). Downloading a missing
paper needs Omri's permission. "Verify" marks a fact found only in an explainer or the registry.

**Working files.** Several of these were written for the earlier framing, which boosted a PRM with telemetry, so their
"relation to ours" text does not describe the standalone method:
- the comparison file `results/ssl_step_threshold_v1/competitors_2026-11-25/comparison_data.json` (no README);
- the reproduction study `results/prmbench_paper_metric_parity_v1/README.md`;
- the registry `docs/research_notes/competitor_registry_2026-10-21/REGISTRY.md`;
- the explainers `docs/research_notes/competitor_explainers_he_2026-10-24/` (checks in `verification/`);
- the benchmark sweep `docs/research_notes/literature_sweep_2026-10-21/BENCHMARKS.md`.

| paper | section | in the repository | status |
|---|---|---|---|
| ProcessBench (Zheng et al., arXiv:2412.06559v4) | 2.1 | `papers/digests/processbench-identifying-process-errors-in-mathematical-reas.md`, extract | digested |
| PRMBench (Song et al., arXiv:2501.03124, ACL 2025) | 2.1, 5.3 | none. PRMScore code: `spectral_utils/prmbench.py` (a port of the official `mr_eval`). Audit: `docs/reviews/PRMBENCH_LITERATURE_AND_CLAIM_AUDIT_20260923_HE.md` | missing; confirm the authors and the PRMScore weights |
| Hard2Verify (arXiv:2510.13744v1) | 2.1 | registry only | missing |
| Socratic-PRMBench (arXiv:2505.23474v1) | 2.1 | registry only | missing |
| PRM800K, "Let's verify step by step" (arXiv:2305.20050) | 2.2 | notes in the benchmark sweep | missing |
| Math-Shepherd (arXiv:2312.08935) | 2.2 | notes in the benchmark sweep | missing |
| The lessons of developing PRMs (Zhang et al., arXiv:2501.07301v2) | 2.2 | `papers/digests/the-lessons-of-developing-process-reward-models-in-mathemati.md` | digested (thin; re-digest) |
| PRISM (Agrawal et al., arXiv:2606.09078v1) | 2.2 | `papers/2606.09078v1.pdf`; explainer `04_PRISM.md`, checked in `verification/VERIFY_03_04.md` | PDF only; extract before quoting (the paper has internal inconsistencies) |
| R-PRM, CARE, Ising over judges | 2.2, 2.6 | PDFs in `papers/` (titles match); explainers 09, 06, 07 | PDF only |
| ARES, SLIDER, BR2-PRM | 2.2 | PDFs matched by title only (verify); explainers 08, 10, 05 | PDF only |
| uPRM (Gadetsky et al., arXiv:2605.10158) | 2.3 | `papers/digests/unsupervised-process-reward-models.md` | digested (the digest's "5.5 GPU-hours" is about 44 GPU-hours) |
| Mind the Gap (Chen et al., ICML 2026) | 2.3 | `papers/digests/mind-the-gap-catching-hallucinations-via-evidence-drop.md`, extract; code audit `docs/reviews/MIND_THE_GAP_CODE_AUDIT_20260927.md`; reproduction `results/mtg_reproduction_v1/` | digested |
| EPR (Moslonka et al., arXiv:2509.04492v2) | 2.4 | `papers/digests/epr.md`, `papers/extracted/epr.md` | digested, but the digest is partly wrong; re-digest |
| Spilled Energy, EDIS, the area under the entropy curve, HALT | 2.4 | digests (EDIS is also `compute_edis` in `spectral_utils/feature_utils.py`) | digested (some thin) |
| Semantic entropy (the original paper) | 2.4 | none. The digest `semantic-uncertainty-quantification-of-hallucinations-in-llm` is a different paper | missing |
| Semantic Entropy Probes (Kossen et al., arXiv:2406.15927) | 2.4 | `papers/digests/semantic-entropy-probes-robust-and-cheap-hallucination-detec.md` | digested; the venue conflicts (the digest says ICML 2024, the extract says preprint) |
| Semantic Energy, LapEigvals, LOS-Net | 2.4 | digests or extracts | digested (some thin) |
| CROP (Cheung et al., arXiv:2605.30085v2) | 2.5 | `papers/digests/crop-conformal-clean-prefix.md`; the extract holds curated sections | digested |
| Inference-time conformal reasoning (Wang et al., ICML 2026, arXiv:2606.08831v2) | 2.5 | `papers/digests/inference-time-conformal-reasoning.md` | digested; the digest's numbers are not in the extract |
| Conformal risk control, Learn-then-Test | 2.5 | none | missing |
| FUSE (Lee et al., arXiv:2604.18547v1) | 2.6 | `papers/digests/fuse-ensembling-verifiers-with-zero-labeled-data.md`, extract; explainer `02_FUSE.md` | digested (thin digest; use the extract) |
| Dawid-Skene; spectral meta-learner (Parisi et al., 2014) | 2.6, 3.3 | none | missing |
| Jaffe et al. 2015; L-SML (Jaffe et al., 2016) | 3.3 | see the theory sources under Chapter 3 | digested (thin digests; full extracts) |
| Deep unsupervised ensembles (RBM, DEEM) | 2.6 | `papers/digests/a-deep-learning-approach-to-unsupervised-ensemble-learning.md`, `papers/digests/unsupervised-ensemble-learning-through-deep-energy-based-models.md` | digested |
| CUSUM, Bayesian online change-point detection | 2.7 | none | missing |

**Numbers quoted in Chapter 2.** These are context, not matched to our data. None of the 36 published rows in the
comparison file is on our halves.

| id | item | value | file |
|---|---|---|---|
| R2.1 | Native Qwen2.5-Math-PRM-7B on all of ProcessBench: tuned threshold vs a label-free one | 72.94 (paper 73.5); 34.8 | `results/prm_boost_processbench_v1/README.md` |
| R2.2 | PRISM's PRMBench gain recovered by a threshold shift of the base PRM | base 65.49; shifted 68.26; PRISM reports 68.0 (explainer, verify) | `results/prmbench_paper_metric_parity_v1/README.md` section 1 |
| R2.3 | Our scoring model as a ProcessBench critic | 19.9 (17.3 greedy), paper-reported | the comparison file |
| R2.4 | CROP's labelled calibration on our earlier score (ProcessBench test) | 44.13 (alpha .2) vs 43.34 | row A6 |
| R2.5 | Mind the Gap reproduced on our Qwen3 telemetry (4,442 erroneous traces) | 37.00 vs the paper's 39.26, for the reading chosen to match, so it is not a comparator | `results/mtg_reproduction_v1/` |
| R2.6 | uPRM on ProcessBench | macro 48.35, computed from four subset F1s in the comparison file | `papers/digests/unsupervised-process-reward-models.md` |

## Chapter 3

| id | item | file | key or line |
|---|---|---|---|
| T3.1 | Definitions of the 11 token channels | `spectral_utils/external_generalization/_bank11/claude_feature_bank_v1.py` | one function per channel |
| T3.1 | `realized_z`, `realized_drv` | `spectral_utils/external_banks_v4.py` | `realized_z` (line 160), `realized_drv` (line 168) |
| T3.1 | The three digit channels | `spectral_utils/digit_feature_family.py` | `token_family` (second-digit probability, digit entropy, its innovation); `step_family` (mean of the top 2 values per step) |
| T3.1 | The chosen-token calibration statistics behind `realized_z` | `spectral_utils/chosen_token_calibration.py` | `token_calibration`; `realized_z` sets step 0 to the mean of the other steps (`despiked_chosen_token_z` in `spectral_utils/external_banks_v4.py`) |
| T3.1 | Assembly of the 16 channels | `results/ssl_feature_diagnostics_v1_2026-11-26/replay/snapshot/results/ssl_one_experiment_v1/extract_steps.py` | the 11 token channels are risk-oriented by `validate_telemetry`; the 5 step channels come from the frozen bank `FEATURES.npz` (`STEP5`, line 32) |
| F3.1 | Correlations of the 16 channels on dev steps | `STEPS_<bench>_C.npz` (dev rows from `SPLIT.json`), read out by `results/syncal_cgcp_frozen_v1_2026-12-03/recipe.py` | no labels needed |
| F3.1 | Group order | `results/syncal_cgcp_frozen_v1_2026-12-03/PARAMS.json` | `benchmarks.<bench>.lsml_corrected.groups` |
| B3.1 | Within-class share of the off-diagonal covariance, .819 to 1.0007 | `results/prm_boost_math_rigor_v1/stage1/STAGE1_DIAGNOSTICS.csv` | column `within_class_share_of_offdiag`. It covers the PRM-fusion views (a PRM risk plus telemetry group scores), 15 dev cells (PRMBench, Socratic, Hard2Verify x 5 PRMs), and it read labels. It does not cover ProcessBench, the standalone model or the method's 16 channels |
| B3.1 | Orientation of the token channels | `spectral_utils/external_generalization/_bank11/claude_feature_bank_v1.py` | `FEATURE_RISK_SIGNS` ("a protocol choice, not a label-fitted calibration") |
| B3.1 | All 16 fitted weights positive | `results/syncal_cgcp_frozen_v1_2026-12-03/PARAMS.json` | `benchmarks.<bench>.weights_corrected` |
| B3.1 | ProcessBench steps after the first error are unlabelled | `export_dev.py` of the replay (per the theory notes) | to confirm the path when writing |

**Theory sources** (the full texts in the repository are arXiv versions; check lemma and equation numbers against the
proceedings before citing):

| paper | file | what the chapter uses |
|---|---|---|
| Jaffe, Nadler, Kluger 2015 (AISTATS; arXiv:1407.7644v2) | `papers/extracted/` for `estimating-the-accuracies-of-multiple-classifiers-without-la` | Lemmas 1-5, Theorem 1, Eqs. 2-3, 8-10, 13-20, Algorithms 1-2 |
| Jaffe, Fetaya, Nadler, Jiang, Kluger 2016 (L-SML; arXiv:1510.05830v2) | `papers/extracted/` for `unsupervised-ensemble-learning-with-dependent-classifiers` | the model (Eqs. 6-8), Lemmas 1-4, Eqs. 14-15 and 19, Algorithms 1-2, Eq. 20 (Parisi's covariance identity) |
| Parisi, Strino, Nadler, Kluger 2014 (PNAS 111:1253-1258) | not in the repository | known only through Jaffe 2015 and 2016 |
| Dawid and Skene 1979 (JRSS C 28:20-28) | not in the repository | known only through Jaffe 2015 and 2016 |
| Shaham et al. 2016 (Dawid-Skene as a one-hidden-unit RBM) | `papers/digests/a-deep-learning-approach-to-unsupervised-ensemble-learning.md`, extract | Section 2.1, Eq. 2 |
| Dror et al. 2017 (the regression analogue) | `papers/digests/unsupervised-ensemble-regression.md` | Eq. 13, Theorem 1 |

Grep note: several extracted files are detected as binary, and plain `grep` then finds nothing without warning. Use
`grep -a`.

## Chapter 4

| id | item | value | file | key |
|---|---|---|---|---|
| A4.1 | Cells | 24 (9 QA, 15 math) | `results/frozen_24cell_benchmark/REPORT.md` | section "Read this first" |
| A4.2 | Answers, question groups | 48,607; 16,195 | `docs/meetings/advisor_update_aug21_2026/leaderboards/release_leaderboard.csv` | rows `metric_id=auroc`, `cell_id=aggregate::macro24-all_24_cells`; columns `n_rows`, `n_groups` |
| A4.3 | The 13 rules, AUROC [95% CI] | from 0.7674 (`dufs_pf_lsml`) to 0.7812 (`deem_b3`); `equal_family_mean` 0.7810 | same CSV | columns `method_id`, `value`, `ci_low`, `ci_high`, `point_rank` |
| A4.4 | Estimated vs hand-set orientation | 0.77409 vs 0.75713; 20 wins, 4 losses; p = 0.000127 | `results/upcr_study/06_orientation/summary.json` | `macro_rho_anchor`, `macro_hand_anchor`, `rho_anchor_vs_hand.{wins,losses,p}` |
| A4.5 | IU-PCR, frozen release | 0.7741 [0.7422, 0.8044] | `results/frozen_24cell_benchmark/REPORT.md` | headline table, row IU-PCR |
| A4.6 | IU-PCR, release leaderboard | 0.7761 | the leaderboard CSV | `method_id=iu_pcr` |

## Chapter 5

| id | item | value | file | key |
|---|---|---|---|---|
| P5.1 | ProcessBench sizes | dev 1,695 answers / 1,423 groups / 12,703 steps; test 1,705 / 1,419 / 12,994 | `SPLIT.json` | `counts.processbench.{answers,groups,steps}_{dev,test}` |
| P5.2 | PRMBench sizes | dev 3,499 / 354 / 47,593; test 3,470 / 353 / 46,610 | `SPLIT.json` | `counts.prmbench.*` |
| P5.3 | Bootstrap | 2,000 draws over question groups, seed 20261118 | `results/syncal_simple_frozen_v1_2026-12-03/RECIPE.md` | section "Development evidence" |
| P5.4 | The bar | one-sided share ≤ 0 below 5% | `CLAUDE.md`, top section | |
| P5.5 | Measures | ProcessBench F1: harmonic mean of the accuracy on erroneous and on clean answers. PRMScore: mean of the F1 of the correct class and of the error class | `papers/digests/processbench-identifying-process-errors-in-mathematical-reas.md` line 18; `docs/reviews/PRMBENCH_LITERATURE_AND_CLAIM_AUDIT_20260923_HE.md` line 43 | check PRMScore against the PRMBench paper and its official `task.py` |
| P5.5b | ProcessBench F1 is averaged over the four subsets | `average F1` = mean of the subset F1s | `results/ssl_feature_diagnostics_v1_2026-11-26/replay/snapshot/results/ssl_one_experiment_v1/ssl_lib.py` | lines 128-135 |
| P5.5c | PRMScore weights in our code | 0.5 x (F1 of valid steps + F1 of erroneous steps) | `spectral_utils/prmbench.py` (both F1s); `spectral_utils/ssl_eval.py` | line 51 |
| P5.6 | PRMBench records | 6,969 = 6,216 raw - 5 duplicates + 758 correct controls; the controls are left out of the pooled counts | `docs/reviews/PRMBENCH_LITERATURE_AND_CLAIM_AUDIT_20260923_HE.md` | line 43 |
| P5.7 | Earlier looks at the test halves | ProcessBench test unused before 2026-11-19; the PRMBench test half had been scored once before | `results/ssl_step_threshold_v1/PROTOCOL.md` line 21; `PROTOCOL_PRMBENCH.md` line 7 | |

## Chapter 6

| id | item | value | file | key |
|---|---|---|---|---|
| M6.1 | The 16 channels and their order | 11 token channels, then 5 step channels | `results/syncal_cgcp_frozen_v1_2026-12-03/RECIPE.md` lines 15-20 and 70-77; `PARAMS.json` | key order of `benchmarks.<bench>.weights1` |
| M6.2 | Position tables (Fig. 6.2) | positions 0-9; 9 and above share one entry | `PARAMS.json` | `benchmarks.<bench>.position_table` |
| M6.3 | Groups and weights (Table 6.2) | K = 4 (ProcessBench), K = 6 (PRMBench); no channel dropped | `PARAMS.json` | `benchmarks.<bench>.lsml_corrected.{K,groups,dropped}`, `benchmarks.<bench>.weights_corrected` |
| M6.4 | Synthetic calibration (Fig. 6.3) | ProcessBench: 2,111 pairs, beta .23, tau 1.5396525250429214, pseudo-measure 26.17. PRMBench: 6,907 pairs, beta .49, tau 1.856337043532685, pseudo-measure 58.35 | `results/syncal_simple_frozen_v1_2026-12-03/CALIBRATION.json` | `betas`; `benchmarks.<bench>.{n_pairs,beta,tau,pseudo_metric_max,curve}` |
| M6.6 | Continuous L-SML; weights from the zero-diagonal eigenvector | | `spectral_utils/fusion_utils.py` | `lsml_continuous`, `sml_fuse_signed`; the `sml_fuse` docstring records the pull toward equal weights (Step 467) |
| M6.7 | The linear map, checked to 1e-8 | | `results/ssl_feature_diagnostics_v1_2026-11-26/replay/snapshot/results/ssl_one_experiment_v1/ssl_lib.py` | `lsml_linear`; its `fusion_utils.py` copy is byte-identical to the live one |
| M6.8 | The loading scale inside the residual | off by sqrt(lambda_1) from Jaffe 2016 Lemma 1 | `spectral_utils/fusion_utils.py` | `_rank1_masked` ("unit"), `_residual_lsml`, `detect_dependent_groups` (K from 2 to 8) |
| M6.9 | Rank normalization | Phi^-1(mid-rank / n_ref), clipped to [.5/n, 1-.5/n]; digit channels on digit-active steps only | `results/syncal_cgcp_frozen_v1_2026-12-03/recipe.py` | `rankgauss_refs`, `rankgauss` |
| M6.10 | The score G and the parameter build | | `results/syncal_simple_frozen_v1_2026-12-03/simple.py`; `results/syncal_cgcp_frozen_v1_2026-12-03/build_params.py` | `score_g`; `main` |
| M6.5 | Calibration budget (Fig. 6.4) | 200 pairs: median test F1 43.29, 96.5% of draws beat the prevalence gate; 25 pairs: 41.29, 61% | `results/ssl_step_threshold_v1/out/SIZE_CURVE.json` | `processbench.curves.all.<n>.{test_q,dev_q,test_share_beats_ref}` |

### Table 6.3 rows

| row | value | file | key |
|---|---|---|---|
| A0 | ProcessBench dev 46.90 vs 43.64, +3.26 [+0.93, +5.62], share .003, 1,148 answers opened | `results/syncal_simple_frozen_v1_2026-12-03/dev_evidence/onescore.json` | `processbench.arms."G synthetic tau".{value,vs_syncal,ci,share_le0,units}` |
| A0 | PRMBench dev 69.03 vs 68.91, +0.12 [-0.05, +0.30], share .095 | `.../dev_evidence/onescore_prmb_rules.json` | `prmbench.arms."GAP and crossing synthetic tau"`, `prmbench.arms.SynCal` |
| A0 | Variant count: about 10, plus 11 (ProcessBench) and 7 (PRMBench) in the checks | `RECIPE.md` "Selection caveat"; `results/syncal_simple_checks_v1_2026-12-03/README.md` | |
| A1 | 1 token 20.42; top-10 35.92; top-20 37.01; longest step 31.78 (8 ProcessBench cells, Qwen3-4B/8B, 4,442 erroneous answers) | `results/token_probability_fusion_v1/STEP_MEASURE.json` | `point.raw__topk1.mean_sla`, `anchor_raw_topk10`, `point.raw__topk20.mean_sla`, `point.control__longest_step.mean_sla` |
| A1 | Contiguous windows about 30; margin over the longest step 4.1 | `docs/experiments/STEP_MEASURE_V1_RESULTS.md` section 1; `docs/experiments/AUDIT_CORRECTIONS_20260919.md` lines 115-145 | |
| A2 | Per-answer L-SML against its equal control: -1.285 [-1.894, -0.665] (Qwen3-8B), -1.087 [-1.854, -0.313] (QwQ-32B); dataset-level L-SML positive across 18 primary contrasts | `results/lsml_external_generalization_v1/evaluation/INTERPRETATION.md` lines 3 and 7 | numbers in `CONTRASTS.json` (same folder) |
| A3 | Test, single look: 43.34 [40.21, 45.87]; no threshold 0.00 | `results/ssl_step_threshold_v1/out/PHASE2_TEST_RESULT.json` | `full.C.{F1,F1_ci}`, `full.C_minus_no_gate.delta` |
| A4 | L-SML minus plain mean, at the earlier version's count. ProcessBench +4.37 [+2.22, +6.52] dev, +2.42 [+0.63, +4.27] test. PRMBench +0.90 [+0.57, +1.22] dev, +0.90 [+0.57, +1.24] test | `results/syncal_day_review_2026-12-02/VERSIONS.json` | `cells.<bench>_<half>.contrasts.corrected_global_vs_corrected_global_mean.{delta,ci}` |
| A5 | PRMScore: method 69.03; threshold alone 66.64; first crossing 63.44; peak 65.28 | `.../dev_evidence/onescore.json` (threshold alone); `.../dev_evidence/onescore_prmb_rules.json` (the rest) | `prmbench.arms."G synthetic tau"`; `prmbench.arms."first crossing synthetic tau"`, `prmbench.arms."peak if crossing synthetic tau"` |
| A5 | Count rule, 6,211 answers: gap 67.57, 80th percentile 65.38, constant 2 67.92, oracle 71.73; gap minus 80th +2.19 [+1.74, +2.63]; gap minus 2 -0.35 [-0.71, +0.01]; no cap 57.8 | `results/error_count_label_free_v1/README.md` lines 12-23; `results/error_count_label_free_v1/CONTRASTS.csv` | rows `TELE_LSML_CONT,E1_GAP-Q80` and `TELE_LSML_CONT,E1_GAP-K2` |
| A6 | ProcessBench test, single look: prevalence gate 38.97, +4.36 [+1.72, +6.88]; true prevalence 41.06, +2.28 [+0.27, +4.26] | `.../out/PHASE2_TEST_RESULT.json` | `full.ref_pihat.F1`, `full.C_minus_ref_pihat`, `full.ctx_true_pi.F1`, `full.C_minus_ctx_true_pi` |
| A6 | Calibrated with labels (test): 44.13 (alpha .2), 43.71 (.304), 35.13 (.1), 24.47 (.05) | `results/ssl_step_threshold_v1/out/CROP_COMPARE.json` | `processbench.rows."CROP alpha=<a>".F1` |
| A6 | Threshold chosen on dev labels: 44.28 at tau 1.6982, against 43.64 | `results/pb_f1_search_v1/agents/agentP4/out/RESULT.json` | `diagnostics_LABEL_USING_post_eval.processbench.real_optimum_fine.{value,tau}`, `references.processbench.ruleC.F1` |
| A6 | PRMBench test, single look: 68.56; no threshold 68.17, +0.39 [+0.00, +0.79]; prevalence gate 65.62 | `results/ssl_step_threshold_v1/out/PRMB_PHASE2_TEST_RESULT.json` | `full.C.PRMScore`, `full.no_gate.PRMScore`, `full.C_minus_no_gate`, `full.ref_pihat.PRMScore` |
| A7 | Clean prefix hosts, ProcessBench, original score: -3.52 [-5.37, -1.96] in sample, -1.54 cross-fitted | `results/ssl_clean_host_calibration_v1_2026-12-02/RESULT.json` | `benchmarks.processbench.scores.original.{in_sample,cross_fitted}.clean_prefix.delta_vs_ref` |
| A7 | 49 or 50 of 50 random subsets do at least as well | `results/ssl_clean_host_calibration_v1_2026-12-02/README.md` section 2 | |
| A7 | Full-answer pairs, PRMBench, corrected score, cross-fitted: oracle hosts 66.92, all hosts 65.97, prefix design 68.94 | `results/ssl_full_answer_clean_host_v1_2026-12-02/RESULT.json` | `benchmarks.prmbench.scores.corrected.cross_fitted.{full_clean,full_all,prefix_incumbent}.PRMScore` |
| A8 | ProcessBench: uncorrected 42.03 (-4.87 [-7.29, -2.48]); zero table 44.06 (-2.84 [-4.93, -0.95]); noise 46.81 to 47.33 (5 seeds) | `results/syncal_simple_checks_v1_2026-12-03/CHECKS_DEV.json` | `processbench.arms."simple rule \| <variant>".{value,vs_simple}` |
| A8 | PRMBench: zero table -0.55 [-0.80, -0.32]; noise -0.77 to -1.09; uncorrected -0.12 | same file | `prmbench.arms."simple rule \| <variant>".vs_simple` |
| A8 | Weights: dominant frequency 0.184 to 0.035; digit channels 0.707 to 1.069 | same file | `processbench.head2_weights.<variant>.{dominant_freq16,digits}` |
| A9 | Fixed tau 1.5397: the gap rule with G > tau 45.89, so the first crossing gains +1.01 [-0.65, +2.58] | same file; `results/syncal_simple_checks_v1_2026-12-03/check.log` line 14 | `processbench.arms."GAP & G > simple tau 1.5397"` |
| A9 | beta .23 (first crossing) against .52 (gap rule); tau weakly determined | `results/syncal_simple_checks_v1_2026-12-03/README.md`, Answer 1 | |

## Chapter 7 (placeholder)

| id | item | file | key or line |
|---|---|---|---|
| E7.1 | Power of the confirmation test | `results/syncal_cgcp_frozen_v1_2026-12-03/CONFIRMATION_PROTOCOL_DRAFT.md` | lines 68-82 |
| E7.2 | The secondary candidate on the ProcessBench test half: +2.22 against the earlier version | `results/syncal_day_review_2026-12-02/VERSIONS.json` | `cells.processbench_test.contrasts.corrected_global_change_point_vs_syncal_frozen` |
| E7.3 | Supervised PRMs (published numbers) | the Chapter 2 digests | |

## Chapter 8 (placeholder)

| id | item | value | file | key or line |
|---|---|---|---|---|
| X8.1 | PRM fusion, PRMBench | 71.44 (Qwen-7B), 72.58 (Qwen-72B), 69.94 (PURE), 67.88 (RLHFlow) | `results/rigorous_recipe_v1/frozen_c4u/RECIPE.md` | lines 83-86 |
| X8.2 | No transfer to Hard2Verify | | `results/rigorous_recipe_v1/c4u_external_v1/` | |
