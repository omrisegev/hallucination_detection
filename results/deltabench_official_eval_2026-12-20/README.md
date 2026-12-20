# DeltaBench official-protocol evaluation, long-context data (2026-12-20)

CPU only, stored scores (PC hd_collection_data/c4u_r1_inputs/crop_ares_all, deltabench_ext cells; Drive cluster_results/prm_boost_crop_ares_benchmarks_v1/).
Official CSV: HF OpenStellarTeam/DeltaBench Deltabench_v1.csv. Reader tokenizer: Qwen2.5-Math-7B-Instruct ef9926d7 (sha256 c0382117).

- `check_data.py` -> `DATA_CHECKS.json`: coverage, text fidelity vs official sections, token census, label consistency.
- `eval_delta.py` -> `EVAL_DELTABENCH.json`: official section macro-F1 (union target), group bootstrap (2,000, seed 20261220), native vs RoPE-extended rows, domains, step-length diagnostic.
- `extra_diag.py` -> `EXTRA_DIAG.json`: per-channel length correlation, length-only and random references.
- `plots.py`: fig1, fig2.
- `deltabench_official.py`: copy from branch claude/rule-c-repro-2026-11-21. `ssl_gap.py`: GAP functions from ssl_lib.py (claude/ssl-one-experiment-2026-11-18), unchanged.
