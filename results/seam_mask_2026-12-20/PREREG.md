# Seam mask + no despike: pre-registration (2026-12-20)

Approved by Omri in the project thread ("כן", 2026-12-20 19:29 IL). CPU only, PC. Written before any metric was read.
Copy of the brief, then the clarifications fixed before the evaluation ran.

## Arms

- **BASE**: stored `hd_collection_data/ssl_one_experiment_v1/steps/STEPS_{processbench,prmbench}_C.npz`.
- **FIX**: the same STEPS tables rebuilt from the raw C-run pickles
  (`raw_C/processbench_C/external_telemetry.pkl`, `raw_C/prmbench_C/prmbench_telemetry.pkl`) with the same builder
  (extract_steps.py token side: mask_like_builders + validate_telemetry; step side: external_banks_v4 realized_z,
  realized_drv, digit family). First the unchanged builder must reproduce the stored STEPS (<= 1e-5). Two changes only:
  1. **Seam mask.** For token t: seam[t] = (the scoring model's top-1 id `top_k_logprobs['ids'][t][0]` decodes to a
     string containing a newline) AND (`gen_token_ids[t]` does not contain a newline). Tokenizer:
     Qwen/Qwen2.5-Math-7B-Instruct `tokenizer.json`. Every token series is computed on the full trace as now; at the
     step readout seam tokens are dropped from the step's token set (if all tokens of a step are seams, the step is
     kept unchanged). Same rule for all channels: the 11 token channels x stats, realized_z sufficient statistics,
     realized_drv rises, digit channels. (ct7_ve1 and the hist series are not columns of the STEPS tables / TELE16,
     so they are not rebuilt.)
  2. **No despike.** realized_z = answer-standardized pooled z WITHOUT the despike step (despiked_chosen_token_z sets
     step 0 to the mean of the other steps and standardizes again; skipped, the first standardization kept).
- Seam share per step index 0..5 printed for PB and PRMBench.

## Fusion / readout (unchanged, both arms)

Method of record TELE16 L-SML R0 + GAP standalone (no PRM), frozen snapshot code
`results/ssl_feature_diagnostics_v1_2026-11-26/replay/snapshot/results/ssl_one_experiment_v1/` (ssl_data.readout top10,
ssl_lib.r0_cols, lsml_linear, gap_flags, pb_metrics, prmscore), as `ssl_stages.step_eval`. Fit label-free on each arm's
own data, separately on the dev half and on the test half (as the pre-registered 2026-11-18 run fitted test on test C).

## Split, metrics, CI

- Split `inputs/SPLIT.json`. Dev reported first; nothing changes after dev; verdict on test.
- PB wrong answers (gold label != -1, `results/prm_boost_processbench_v1/local/processbench_gold.json`):
  - **hit@1** = argmax of the fused step score == first error. Clarification fixed now: primary = pooled share over
    the wrong answers of the half; the macro over the 4 subsets is reported beside it.
  - **SLA** of the GAP first flag (ssl_lib.pb_metrics 'macro SLA').
  - **early-alarm rate** = GAP first flag before the first error (share of wrong answers, pooled).
  - **argmax at step 0** = share of wrong answers whose argmax is step 0 (all-answer share reported beside it).
- PRMBench: official PRMScore of the GAP flags (ssl_lib.prmscore, labels `inputs/prmbench_C_labels.json`, 'correct'
  rows out as in ssl_data).
- 95% CI: paired bootstrap over the SPLIT groups of the half, 2000 resamples, seed 0 (numpy default_rng(0)); the same
  group draws for BASE and FIX.

## Checks and go rule

- BASE must reproduce the stored method-of-record numbers (PRMBench test PRMScore 68.05; full-pool PRMScore 68.26 and
  PB SLA 38.62 of the 2026-11-18 parity) before FIX is read. If parity or reproduction fails: stop and report.
- **GO** if PB test hit@1 delta (FIX - BASE) CI lower bound > 0 AND PRMBench test PRMScore delta >= -0.3; else **NO-GO**.
