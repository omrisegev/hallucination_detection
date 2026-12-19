# ReTraceQA telemetry v1 (2026-12-19)

Plan (approved by Omri 2026-12-19): `PLAN.md`. Execution steps for the PC RC session: `RC_RUNBOOK.md`.
Scripts: `prepare_retraceqa.py` (S0 inputs, split, sealed labels), `gen_donors.py` (S1 V4 donors),
`make_variants_rtq.py` (S2 V3/V4). Driver change: `cluster/run_prmbench_prm_telemetry.py --prompt-style chat_system`
(per-row system prompt; frozen styles unchanged). Data facts: `DATA_STATS.txt`, `HF_SHA256SUMS.txt`.
CPU tests 2026-12-19 (cloud): S0 2,421 rows (dev 1,218 / test 1,203); S2 with fake donors V3 345 / V4 2,338;
chat_system prompt OK for Qwen2.5-1.5B/3B/7B, Qwen2.5-Math-7B, Phi-4-mini (Llama tokenizers gated: checked on AIRCC).
