# Seam mask + no despike inside frozen SynCal-corrected-simple-v1: pre-registration (2026-12-20)

Approved by Omri on a decision card ("SynCal עם FIX", 2026-12-20 21:41 IL): build V3/V4 with the mask, run frozen
SynCal on ProcessBench + PRMBench, BASE vs FIX, pre-registered, CPU on the PC. Written before any FIX number of this
experiment was computed. The earlier TELE16 R0 + GAP result of the same FIX (`README.md`, NO-GO) was already known.

## The FIX (unchanged from `PREREG.md`)

Exactly the `build_steps.py` rule: seam tokens (scoring model's top-1 decodes to a newline, provided token has none)
dropped from every step readout of every channel; realized_z without the step-0 despike. Same rule for C, V3 and V4.

## Arms

- **BASE**: stored STEPS tables. C = `hd_collection_data/ssl_one_experiment_v1/steps/STEPS_<bench>_C.npz`; V3/V4 =
  the tables SynCal was frozen on (`ssl_drop_energy_js_dev_v1_2026-11-26/inputs/steps/STEPS_<bench>_V3/V4.npz`; content
  equal to `rerun_v34_2026-11-30/steps/`, checked).
- **FIX**: C = `steps/STEPS_<bench>_FIX.npz` (built earlier today, parity PASS); V3/V4 rebuilt with `build_steps.py` from
  `rerun_v34_2026-11-30/runs/<bench>_V3|V4/*.pkl`. The BASE rebuild of V3/V4 must match the SynCal V3/V4 tables
  (<= 1e-5, build_steps parity gate); otherwise stop and report.
- Sidecars: `SIDECAR_<bench>_V3/V4.jsonl` (same files, md5 checked) for both arms.

## Procedure (frozen code, not edited: simple.py, recipe.py, calibrate.py, build_params.py, PARAMS, run_any.py)

1. `run_any.py --acceptance` must PASS (PARAMS within the accepted 2026-12-05 rule, TAU to 1e-12).
2. **Deviation from the brief, forced by the data:** V3/V4 exist only for dev parents (`VARIANTS_V34_REPORT.json`
   "side": "dev only"). So, for each arm and benchmark, stages 3-4 run exactly as frozen on the **dev half**: stage 3
   fit label-free on the dev C answers, stage 4 TAU from the dev synthetic pairs (`run_any.stage3`, `pair_pools`,
   `stage4`, subset-mode prefix). Stage 5 applies these dev-fitted parameters and TAU unchanged to the dev half and
   to the **test half** (`SPLIT.json`). The test half is never used for fitting or calibration in either arm.
   For BASE this must reproduce the frozen PARAMS and TAU (it is the acceptance computation with the dev mask).
3. BASE dev must reproduce the stored dev numbers of the simple candidate: PB F1 46.90, PRMScore 69.03 (+-0.01;
   `syncal_simple_checks_v1_2026-12-03/README.md`). Else stop and report. (43.64 / 68.91 are frozen SynCal itself, the
   comparator in that table, not this candidate.)

## Metrics (BASE and FIX; dev first, nothing changed after dev; verdict on test)

ProcessBench (pool drops empty steps; predictions and labels in the pool's step index):
- **official ProcessBench average F1** of the rule "first step with G > TAU" (`ssl_lib.pb_metrics`), the go metric.
- hit@1: argmax of G == first error, pooled over wrong answers.
- early alarm: first flag before the first error, share of wrong answers.
- first flag at step 0: share of all answers whose first flag is step 0 (and among wrong answers beside it).
PRMBench: official PRMScore of the flags "GAP and G > TAU" (`ssl_lib.prmscore`, labels and keep from `ssl_data.load_pool`
as in `evaluate.py`).
95% CI: paired bootstrap over SPLIT groups of the half, 2000 resamples, numpy default_rng(0), same draws for both
arms; TAU and all parameters fixed as fitted (not refitted inside the bootstrap).

## Go rule

**GO** if PB test F1 delta (FIX - BASE) CI lower bound > 0 AND PRMBench test PRMScore delta >= -0.3; else **NO-GO**.
