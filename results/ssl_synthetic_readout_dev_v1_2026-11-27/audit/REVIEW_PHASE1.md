# Phase1 fatal-issue review

**Verdict: PASS for the reviewed frozen phase1 artifacts; no fatal methodological or implementation defect found.** The executable clarifications resolve the previous pre-freeze blockers. This is a bounded implementation and arithmetic audit, not an independent rerun of readout extraction, L-SML fits or the complete threshold search. No real correctness arrays or phase2 outputs were opened. Only this review was written; parent code and artifacts were not modified.

## Reviewed boundary

Primary sources: `PROTOCOL.md` and `phase1.py` in `/Users/osegev/Desktop/hallucination_detection/results/ssl_synthetic_readout_dev_v1_2026-11-27/`. Inspected the called functions in `results/ssl_drop_energy_js_dev_v1_2026-11-26/run.py`, its imported direction-flip module, and archived `ssl_data.py`, `ssl_lib.py`, `run_analysis.py` under `results/ssl_feature_diagnostics_v1_2026-11-26/replay/snapshot/results/ssl_one_experiment_v1/`. Numerical checks used the main repository `.venv/bin/python -B` and only feature/identity fields, synthetic metadata and phase1 outputs.

The completed `PHASE1_RESULT.json` says PASS. Independently checked every current source hash in `PHASE1_MANIFEST.json` and every artifact hash in `PHASE1_FREEZE.json`; all matched. This review does not establish what another concurrent process has or has not read.

## Split mapping and screening — passed

Independently reconstructed canonical group hashing, PB composition strata and floor cuts, then compared every saved real and synthetic group assignment. ProcessBench has 568/283/285/287 question groups in FIT/validation/calibration/evaluation, totaling 1,423. PRMBench has 141/71/71/71, totaling 354. All original feature-row uids resolve to the stated dev group in the original split. Groups cannot cross the four sides through the single mapping.

Verified all 421 PB and 3,418 PRMB non-skipped V4 donor records: donor uids resolve to the same canonical dev group as their parent; zero missing donors or group/side mismatches. Thus the lack of an explicit donor-fold assertion in the new loop is not a leakage defect on these inputs.

Recomputed screening directly from saved original/corrupted injected-step token lengths: strictly positive lengths and inclusive ratio [0.8,1.25]. All eligibility bits matched. Eligible family counts by side are:

- PB FIT 670/77; validation 333/37; calibration 345/49; evaluation 342/44 (V3/V4), 1,897 total.
- PRMB FIT 1,359/601; validation 690/315; calibration 723/312; evaluation 716/335, 5,051 total.

Both families exceed 20 on each benchmark's FIT and validation side. Code also asserts PB validation/calibration domain coverage and nonempty calibration. Pair arrays have exactly two prefix-answer halves; saved offsets span all pseudo-score rows. Parent-to-real-fold lookup, pair group identity and saved real group arrays agree with the canonical mapping.

## Guards, arrays and calibration path — passed

The candidate computations use finite top-k values, singleton drop1 fallback, exact stored all-token statistics and PRMB answer-local empty fills. Prefix realized_z is restandardized before each prefix's head transforms. The eleven selected token columns and five fixed columns are mixed independently; RankGauss and within-answer transforms act columnwise, so mixing separately computed channel columns is consistent with the chosen bank. No extra L-SML standardization is introduced. Real-reference transforms and fusion use all unlabeled real dev rows, as authorized.

Independently recalculated all 198 recorded FIT candidate guard booleans (2 benchmarks × 11 channels × 9 candidates), checked their finite statistics, and verified the accepted channels' validation guard and 10%/5% nuisance-reduction inequalities. The implementation uses the FIT top10 polarity on validation, family-specific equal question-group mass, half ties, and candidate-specific real-reference SD. It does not multiply a raw win rate by polarity or flip deployed feature signs.

Recomputed the combined bank's validation signed wins and standardized effects directly from exported real/pseudo scores, family/fold masks and source-group multiplicities: all 32 scalars matched the stored baseline/selected responses across both benchmarks. Both combined response and profiled-validation endpoint guards passed in the saved result; neither benchmark globally reverted. The actual validation endpoint optimization was inspected in `A.calibrate`, not independently rerun.

Validation profiles are discarded. Each bank/fusion receives its own calibration-fold threshold from matching pseudo-original GAP candidates, empirical family pooling, the stated 101-point beta grid and largest-beta tie rule. Beta=1 is minus infinity; final comparison is strict greater-than. All eight saved real final-flag arrays matched GAP AND score2>tau. Saved selected mean real/pseudo maps reconstruct from their declared weights. The producer's exact top10 matrix, synthetic prefix-value/order, original weight/score and frozen flag assertions remain intact and the run completed them; these parity fits were not repeated in this review.

## No-real-label path and freeze — passed within inspected scope

`features()` explicitly indexes only its feature/identity allowlist in the lazy real-dev NPZ; it does not iterate over all real fields. Its allowlist excludes lab, err, keep, classification and generator. Real step-table schemas contain telemetry and identity metadata, not correctness arrays. Synthetic baseline NPZs contain pseudo labels only. `D.load_pool` is called for V3/V4; its real-label C branches and `D.load_all` are not called. The imported evaluation functions that reference real labels are definitions, not executed phase1 paths. The inspected module entry points are main-guarded. SHA256 reading complete source NPZ bytes is an integrity operation, not decoding correctness arrays into model selection.

Only synthetic kerr labels enter `A.calibrate`. Evaluation synthetic pairs receive frozen feature transformations and predictions but are not used by selection, validation guards or deployed tau selection. This is the documented transductive held-out SSL-calibration design, not an inductive split. Predictions, selected inputs, choices and parameter plans are produced before `PHASE1_FREEZE.json` marks readiness. All freeze hashes currently match. Real-label evaluation belongs to phase2 after that boundary.

## Nonfatal edge cases, not reasons to invalidate this run

- `response()` uses max(SD,1e-12), while the prose says SD<=1e-12 uses 1. Current selected feature matrices have minimum column SD 0.7634 (PB) / 0.8469 (PRMB), and inspected guard values are finite; this is an edge-policy discrepancy, not evidence of an affected present selection. Align the convention for a future version rather than silently changing a frozen run.
- The source manifest does not enumerate every executed dependency (notably ssl_data.py, run_analysis.py, ssl_stages.py, the direction-flip module and SPLIT.json), and FEATURE_KEYS is declared in code rather than separately exported. Current files and frozen result are internally consistent; archive these exact dependencies when packaging the experiment to strengthen replay provenance. Do not rerun or change choices merely to add provenance.

No phase2 implementation, bootstrap validity filter, official real metrics, empirical improvement or untouched-confirmation claim is approved by this review. The documented validity filter should be checked against phase2 separately. No additional user confirmation is needed to continue the already authorized evaluation from this reviewed freeze.

Reviewed SHA256 values:

- `PROTOCOL.md`: `87abef936f286b107201bef721b5cf1f4895f663991da4cd6131db5b36fe81e4`
- `phase1.py`: `e28d5a0e5c9db01c169f1df903f826065fa4552847993e2b09f75db887bbfd2c`
- `PHASE1_FREEZE.json`: `cf39c142957856929b5776f725119b7068e7a38cb8b73b664dac9c7d36676318`
