# tok_v3v4 - token tables of the V3/V4 corrupted answers (re-run 2026-12-01)

Supersedes MISSING.md in this folder (kept, not deleted). The original V3/V4 raw telemetry (2026-11-18, cycle2) was lost; Omri approved a re-run on 2026-11-30.

- Model: Qwen/Qwen2.5-Math-7B-Instruct, revision ef9926d75ab1d54532f6a30dd5e760355eb9aa4d, mode instruct, prompt qwen_cot_chat, top-K 50 (same as the original manifests; every statistic in manifest.json identical, only paths / job ids / timing differ).
- Inputs: make_variants_v34.py (md5 c6c5d9bd..., identical to commit aad94fc) re-run on AIRCC cycle4; the 4 SIDECAR files and the PB answer files are byte-identical to the 2026-11-18 originals; VARIANTS_V34_REPORT.json differs only in its runtime field.
- Pipeline: frozen cycle4 checkout code_ssl_one_v1 (SYNC 88cff096), aircc/submit.sh; V3 strict smoke prefix check, V4 PREFIX_TOL=inf (Omri 2026-11-18 decision, as the original). Jobs 399329-399332 COMPLETED, every step exit 0.
- STEPS parity: STEPS rebuilt from the new raw data are bit-identical to the original STEPS_*_V3/V4.npz (ids, order, offsets, ntok, all 11 token stats, top-48 values and 5 step channels: max abs diff 0.0). See parity/STEPS_PARITY_*.json.
- Token export: results/realized_z_stability_v1/token_level/tok_extract.py (branch claude/project-thread-oayp5k; same schema as TOK_*_C.npz). Extractor gate NaN-strict; an independent all-row rebuild with tl_lib (span expansion, handles overlapping spans) is in parity/TOK_CHECK.json.

| file | records | steps | tokens | overlapping-span steps | extract gate max err rz / rd / cs | all-row rebuild max err rz / cs / rd | status | SHA-256 |
|---|---|---|---|---|---|---|---|---|
| TOK_processbench_V3.npz | 1690 | 12674 | 1081978 | 0 | 1.7e-07 / 6.0e-08 / 4.8e-07 | 1.1e-06 / 4.8e-07 / 6.0e-08 | PASS | d0b33e7e22a6310674794f699d3b0660799600f5400c6e7d31eba2198eb6c1a6 |
| TOK_processbench_V4.npz | 421 | 3676 | 312076 | 0 | 1.4e-07 / 6.0e-08 / 4.8e-07 | 3.7e-07 / 4.8e-07 / 6.0e-08 | PASS | 0be5d28b667e69fe2e1c5016d56b6b6094c001cbe42e17baa7b8c2b7e3180606 |
| TOK_prmbench_V3.npz | 3489 | 47431 | 1314766 | 9 | 2.4e-07 / 6.0e-08 / 4.8e-07 | 3.9e-07 / 4.8e-07 / 6.0e-08 | PASS | 17f1afee69927d38929c81b0d1f0bb954012eddf70fb82e09735604b05562f00 |
| TOK_prmbench_V4.npz | 3418 | 46681 | 1286292 | 6 | 2.4e-07 / 6.0e-08 / 4.8e-07 | 3.1e-07 / 4.8e-07 / 6.0e-08 | PASS | 2c69b613d9dd0c0c9fb12a89a1614199718f52b1b6714274deb5e114d383fe77 |

## Sources (raw, on Drive, md5-checked)

| run | job | raw telemetry | run_identity / manifest |
|---|---|---|---|
| processbench_V3 | 399329 | gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/processbench_V3/external_telemetry.pkl | gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/processbench_V3/run_identity.json, manifest_rerun_2026-11-30.json (copies in run_identity/) |
| prmbench_V3 | 399330 | gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/prmbench_V3/prmbench_telemetry.pkl | gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/prmbench_V3/run_identity.json, manifest_rerun_2026-11-30.json (copies in run_identity/) |
| processbench_V4 | 399331 | gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/processbench_V4/external_telemetry.pkl | gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/processbench_V4/run_identity.json, manifest_rerun_2026-11-30.json (copies in run_identity/) |
| prmbench_V4 | 399332 | gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/prmbench_V4/prmbench_telemetry.pkl | gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/prmbench_V4/run_identity.json, manifest_rerun_2026-11-30.json (copies in run_identity/) |

Inputs, re-run STEPS, smoke reports, job step logs and slurm logs: gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/rerun_v34_2026-11-30/ (43 files).
Step tables used as reference: the original STEPS_<bench>_<V>.npz in gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/steps/ (bit-identical to the re-run copies).

Each TOK file: uids, step_off, nonempty, tok_off, span (answer-local token spans per step), cs (risk-oriented chosen_surprisal per token), ex (excess surprisal), ve (varentropy), cens, tid, pa (token index in answer), ps (token index in step), rz_base/rd_base/cs_base (step values rebuilt for the gate), info (json).
Note: 9 (PRMB V3) and 6 (PRMB V4) steps share tokens with a neighbouring step (overlapping spans); use span expansion (tl_lib.Tok.x_tok/x_step), not a token->single-step map.
