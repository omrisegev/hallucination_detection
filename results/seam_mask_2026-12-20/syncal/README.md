# Seam mask + no despike inside frozen SynCal-corrected-simple-v1 (2026-12-20): NO-GO

**What happened.** I gave the frozen SynCal-simple pipeline the FIX tables (seam mask, no despike) for C, V3 and V4,
refitted it label-free and recalibrated TAU on the synthetic pairs, exactly as frozen. With FIX the method flags fewer
answers at step 0 and raises fewer early alarms in both halves (CIs below 0). But ProcessBench test F1 fell by -1.23
[-2.97, +0.43] and PRMBench test PRMScore fell by -0.53 [-0.80, -0.26]. Under the pre-registered rule
(`../PREREG_SYNCAL.md`) the verdict is **NO-GO**.

CPU only, PC. Approved by Omri on a decision card (2026-12-20 21:41 IL). Labels were read only after every fit and TAU.

## Checks before reading FIX

| Check | Result |
|---|---|
| `run_any.py --acceptance` | PASS (`RUN_ANY_ACCEPTANCE.json`; PARAMS within the accepted 2026-12-05 rule, TAU diff 4e-16 / 9e-16) |
| BASE fit on the dev mask of the full stored C table vs frozen PARAMS / TAU | PASS, both benchmarks |
| BASE dev reproduces the stored dev numbers | PB F1 46.90 (stored 46.90), PRMScore 69.03 (stored 69.03) |
| BASE rebuild of V3/V4 vs the V3/V4 tables SynCal was frozen on | PASS, max diff 2.4e-7, all four (`../steps/STEPS_*_V*_FIX.build.json`) |
| Sidecars | same md5 as `rerun_v34_2026-11-30/inputs` |

**Deviation from the brief (data-forced, in the prereg):** V3/V4 exist only for dev parents. So stages 3-4 ran on the
dev half for each arm, and the dev-fitted parameters and TAU were applied unchanged to the test half. Note: this is
the first time SynCal-simple was scored on the test half (BASE test numbers below).

## TAU (calibrated on the 2,111 / 6,907 dev synthetic pairs)

| | ProcessBench TAU (beta) | PRMBench TAU (beta) |
|---|---|---|
| BASE | 1.5397 (.23) | 1.8563 (.49) |
| FIX | 1.7111 (.21) | 1.8419 (.47) |

## Results (delta = FIX - BASE; paired group bootstrap, 2000, seed 0; parameters and TAU fixed)

ProcessBench (dev 1,695 answers / 1,095 wrong; test 1,705 / 1,126):

| Metric | Dev BASE | Dev FIX | Dev delta [95% CI] | Test BASE | Test FIX | Test delta [95% CI] |
|---|---|---|---|---|---|---|
| official F1 (go metric) | 46.90 | 47.46 | +0.56 [-0.77, +1.90] | 46.62 | 45.39 | **-1.23 [-2.97, +0.43]** |
| hit@1 (argmax G, wrong answers) | 35.16 | 35.80 | +0.64 [-0.66, +1.88] | 35.08 | 34.99 | -0.09 [-1.21, +1.06] |
| early alarm (first flag before first error) | 30.32 | 27.58 | -2.74 [-3.84, -1.69] | 27.71 | 25.22 | -2.49 [-3.58, -1.40] |
| first flag at step 0, all answers | 13.10 | 11.62 | -1.48 [-2.25, -0.75] | 12.61 | 11.32 | -1.29 [-2.12, -0.52] |
| first flag at step 0, wrong answers | 15.53 | 14.43 | -1.10 [-1.99, -0.27] | 14.57 | 13.41 | -1.16 [-2.18, -0.18] |
| answers opened (any flag) | 67.73 | 63.48 | -4.25 [-5.22, -3.30] | 69.03 | 64.99 | -4.05 [-5.02, -3.12] |

PRMBench (dev 3,499 answers; test 3,470):

| Metric | Dev BASE | Dev FIX | Dev delta [95% CI] | Test BASE | Test FIX | Test delta [95% CI] |
|---|---|---|---|---|---|---|
| official PRMScore | 69.03 | 68.64 | -0.39 [-0.71, -0.10] | 68.68 | 68.15 | **-0.53 [-0.80, -0.26]** |

Go rule: PB test F1 CI lower bound > 0 (-2.97: fails) AND PRMBench test delta >= -0.3 (-0.53: fails) -> **NO-GO**.

Notes, not part of the verdict: FIX cuts step-0 flags and early alarms in both halves, but the recalibrated TAU is
higher on PB, so about 4 points fewer answers are opened; on test this costs more found first errors than it saves in
false alarms. The two changes (mask, no despike) were tested together. One run, one recalibration; the PB pseudo-metric
curve is flat near its maximum (frozen-record note), so TAU itself is uncertain.

## Files

`syncal_eval.py` (repro / dev / test), `build_v34.sh` (V3/V4 rebuild), `RESULTS_SYNCAL.json`, `RUN_ANY_ACCEPTANCE.json`,
logs in `../logs/build_*_V*.log`. The four V3/V4 FIX tables (117 MB) are on Drive:
`gdrive:hallucination_detection/cluster_results/seam_mask_2026-12-20/syncal/`.
