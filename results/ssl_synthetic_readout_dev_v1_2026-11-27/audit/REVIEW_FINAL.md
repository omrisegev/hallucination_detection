# Final independent evaluation audit

**Audit verdict: PASS. Experiment success verdict: NOT MET.** No fatal metric, evaluation-mask, pairing, bootstrap-validity or frozen-hash issue was found. The prespecified primary contrast improves PRMBench but does not establish improvement on ProcessBench. This is a completed evaluation of fixed predictions; no recalibration, readout selection, fusion fitting or parameter changes were performed.

## Sources and verification scope

Experiment root: `/Users/osegev/Desktop/hallucination_detection/results/ssl_synthetic_readout_dev_v1_2026-11-27/`.

Read `evaluate.py`, `RESULT.json`, phase1 parameter/result records and frozen prediction arrays. Ground truth came only from the existing dev replay arrays at `/Users/osegev/Desktop/hallucination_detection/results/ssl_feature_diagnostics_v1_2026-11-26/replay/{processbench,prmbench}_dev.npz`. Real-label access in this review occurred after the previously reviewed phase1 freeze, as authorized. No test data were accessed.

Independent arithmetic used the main `.venv/bin/python -B`, without invoking the parent's evaluator or refitting anything. Reconstructed first-flag predictions and PB macro-subset error/clean accuracies and harmonic F1 directly; reconstructed PRMB pooled error-positive confusion counts and the symmetric average of valid/error F1 directly from steps. Independently regenerated question-group draws, metric distributions and paired contrasts. All 20 method/panel metric points and intervals and all 20 contrast points and intervals matched `RESULT.json`, with maximum absolute numerical difference 7.11e-15. `FINAL_NUMERICAL_AUDIT.json` contains per-method PB hit/denominator counts, PRMB confusion counts, points, intervals, contrast values, source hashes and individual hash-check results.

## Primary population masks and counts

Real-answer membership matches the frozen canonical group mapping exactly; every answer in an evaluation question group is included, and no evaluation group is assigned to FIT/validation/calibration. The primary mask is evaluation-group membership, not synthetic pair eligibility, a favorable correctness subset, or a step mask.

- ProcessBench primary: 343 answers, 287 question groups, 2,530 steps. Official scoring includes all 343 answers; correctness remains first-error/no-error, not per-step truth on unknown later suffixes. Domain error/clean answer counts are gsm8k 21/21, math 61/44, olympiadbench 60/35, omnimath 76/25. Selected L-SML first-error hits total 73 and clean-answer hits total 62; all domain hit counts match the report.
- PRMBench primary: 716 exported answers, 71 question groups, 9,317 steps. Official evaluation excludes 78 synthetic correct controls and 1,046 steps, leaving 638 answers / 8,271 steps. Selected L-SML error-positive confusion counts are TP=636, FP=594, TN=6,377, FN=664. There are 1,300 erroneous and 6,971 valid official steps. These yield PRMScore 70.6493305.
- Secondary full-dev panels reproduce PB 1,695 answers / 1,423 groups / 12,703 steps, and PRMB 3,499 exported answers / 354 groups / 47,593 steps, reduced to 3,119 answers / 42,139 official steps. Full-dev frozen-current metrics reproduce PB 43.6361866 and PRMB 68.9099448.

The reported PRMB zero-flag share uses all exported answers, including controls; official PRMScore, recall and false-error rate use the official keep mask. This distinction is consistent with the implementation, and should remain explicit in any subsequent presentation.

## Paired bootstrap validity

Recreated 2,000 question-group resamples for each of four benchmark/panel combinations using seed 20261127. Each resample draws the panel's original number of groups with replacement and retains every answer/step in a group with its multiplicity. All methods share the same draws, and contrasts are computed from paired draw-wise metric differences rather than subtracting interval endpoints.

Independently checked validity against the documented rule: PB needs error and clean answers in all four domains; PRMB needs both true step classes within the official keep mask. All 2,000/2,000 draws were valid in EACH panel, so 8,000 draws were regenerated and none discarded. Point estimates are excluded from percentile intervals. The same validity mask applies to all methods; there is no method-specific favorable resampling. Intervals condition on the frozen readouts, normalization, fusion and calibration; they do not include fitting/selection uncertainty.

## Primary and attribution contrasts

All differences below are percentage points with paired 95% percentile intervals on primary evaluation groups.

- Selected L-SML versus matched top10 L-SML: PB 40.4187 versus 41.4552, delta **−1.0365 [−7.8295, 5.7904]**. This is inconclusive, not evidence of improvement and not significant evidence of harm.
- The same contrast on PRMB: 70.6493 versus 68.7259, delta **+1.9234 [0.5125, 3.2595]**. This supports improvement against the matched recalibrated top10 baseline on this development split.
- Selected mean versus top10 mean: PB **+2.3061 [−3.4469, 8.6542]**; PRMB **+0.4694 [−0.5598, 1.5076]**. Neither primary interval excludes zero.
- L-SML versus mean within the selected bank: PB **+1.5796 [−3.5493, 6.7039]**; PRMB **+1.0746 [−0.3813, 2.4638]**. Neither establishes an L-SML advantage on primary groups.
- L-SML versus mean within top10: PB **+4.9222 [−0.9263, 11.1323]**; PRMB **−0.3793 [−1.5875, 0.7967]**. Neither primary interval excludes zero.

Against contextual frozen-current flags, selected L-SML is PB −0.8384 [−7.6314, 5.9059] and PRMB −0.3556 [−1.6188, 0.7773]. The PRMB gain against the matched top10 baseline must not be presented as beating the historical frozen method: matched top10's recalibration lowers its point score from contextual 71.0049 to 68.7259 on these groups. The matched comparison remains the correct prespecified primary comparison because calibration access is equalized.

Secondary full-dev selected-versus-matched-top10 changes are PB −0.4081 [−3.2622, 2.2422] and PRMB +1.5176 [0.9201, 2.1066]. Full-dev includes selection/validation/calibration groups and must remain descriptive. Positive full-dev L-SML-versus-mean intervals cannot replace the inconclusive primary attribution intervals.

## Integrity and interpretation limits

Every hash in `PHASE1_FREEZE.json` and `PHASE1_MANIFEST.json` matched before and after independent calculations. `RESULT.json`, `evaluate.py` and the reviewed freeze/protocol hashes also remained unchanged over the audit. No edge-SD change or omitted-dependency patch was made. The parent's separate dependency snapshot can improve replay provenance without rerunning choices.

`RESULT.json` correctly records `primary_success=false`: the requirement was positive primary intervals on BOTH benchmarks. The result supports a PRMB development gain under matched calibration, not a joint benchmark win, a proven causal length/nuisance mechanism, or superiority of learned fusion over mean. Held-out groups remain transductively visible as unlabeled features and these are already-used development benchmarks. This audit verifies the requested official endpoints, masks, counts and contrasts; it does not independently rederive every secondary held-out synthetic response/nuisance diagnostic or bootstrap the full selection procedure.
