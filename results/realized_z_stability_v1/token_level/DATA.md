# realized_z_stability_v1 data manifest (2026-11-30)

Drive folder: gdrive:hallucination_detection/cluster_results/realized_z_stability_v1/. Code: branch claude/project-thread-oayp5k, results/realized_z_stability_v1/{token_level,agent_feature_fix,readout_calib}.

## Uploaded here

| file | bytes | md5 | what | read by |
|---|---|---|---|---|
| frozen/agent_feature_fix/FINAL_EVAL.json | 20072 | d4a1ad309121da67f1ffa25b00c589e2 | step-level T1..T5 results (reference) | agent_feature_fix/REPORT.md |
| frozen/agent_feature_fix/PB_F1_GATES.json | 4471 | 0d653812b4dae6e6c77c20a9735ab46c | PB F1 oracle/true-pi gates for T1/T1b | agent_feature_fix/REPORT.md |
| frozen/agent_feature_fix/SCREEN_DEV.json | 19919 | d64f3a63f2c8bf39efe737ff3d352408 | step-level dev screen | agent_feature_fix/REPORT.md |
| frozen/agent_feature_fix/SYN_FUSED_WITHIN.json | 900 | cf0951518e3251b445939fa3b3711de6 | synthetic fused within-AUC | agent_feature_fix/REPORT.md |
| frozen/token_level/FINAL_EVAL.json | 67742 | e75a7c4a0940d3be8090b1c5a698cfb4 | token-level results dev+test+devtab | REPORT.md |
| frozen/token_level/FROZEN.json | 991 | fdd143fcc8857f97e6b22c90a758641f | frozen candidate list + selection rule, declared before test | tl_eval.py final |
| frozen/token_level/SCREEN_DEV_prmbench.json | 18571 | 151076b40d2046463ed7eb60c996c82f | PRMB dev screen | REPORT.md |
| frozen/token_level/SCREEN_DEV_processbench.json | 36138 | 8dd30b8639ffe7b86dbcb1f21312b67c | PB dev screen | REPORT.md |
| frozen/token_level/SIGNFLIP_TEST.json | 1518 | 4fe1ee06b1e0462fee2de930cfd0b11e | PB/PRMB realized_z error-vs-correct by position | REPORT.md |
| frozen/token_level/TABLES.json | 32595 | 82005aae5d45d886774717b5c6a9cc54 | label-free tables: token position null (cs, excess) per cell, dev/test fit; T1 per-position medians dev/test | reference (tl_eval recomputes them; dump_tables.py writes) |
| gold/processbench_gold.json | 385441 | 23dafb4253329c7cfceba43c0033ac6d | PB gold first-error labels (copy of results/prm_boost_processbench_v1/local/processbench_gold.json) | agent_feature_fix/common.py (GOLD) -> ssl_data.load_pool |
| step_tables/POINTER.md | 581 | cc117dbea5f449557e5e64358653b559 | pointer to step tables + inputs already on Drive | - |
| token_tables/TOK_prmbench_C.npz | 33621065 | ab0c8fcd5ee7eeab025db980d7915533 | same, PRMBench C run (6969 answers, 2,575,226 tokens); parity PASS | same |
| token_tables/TOK_processbench_C.npz | 27164743 | f98892b8284b760812c68c776e9af577 | per-token cs/excess/varentropy/censored/token id/positions + step spans, PB C run (3400 answers, 2,189,892 tokens); parity PASS vs STEPS | tok_extract.py (writes); tl_lib.Tok, tl_eval.py, dump_tables.py, signflip.py |
| token_telemetry/POINTER.md | 581 | 47fbaf0d9e4019dbc322e5bb1dd0ca1d | pointer to raw per-token pkls already on Drive | - |

## Already on Drive (md5-checked against the copies used, 0 differences; not re-uploaded)

| Drive path | content | read by |
|---|---|---|
| gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/processbench_C/external_telemetry.pkl (950,608,137 B) | raw per-token telemetry PB C run (+ manifest.json, run_identity.json) | tok_extract.py |
| gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/runs/prmbench_C/prmbench_telemetry.pkl (1,120,940,406 B) | raw per-token telemetry PRMB C run (+ manifest.json, run_identity.json) | tok_extract.py |
| gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/steps/STEPS_{processbench,prmbench}_{C,V1..V8}.npz (17 files) | step tables | ssl_data.load_pool, tok_extract.py |
| gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/inputs/ (22 files: SPLIT.json, prmbench_C_labels.json, SIDECAR_*.jsonl, VARIANTS_*.json) | dev/test split, PRMB labels, synthetic sidecars | ssl_data.load_pool |

## Layout for a rerun

Put steps/, inputs/ and token_tables/* (as tokens/) under one root W; set env RZ_W=W (token_level/tl_common.py), or use the cloud default /mnt/user-data/uploads/hd_collection_data/ssl_one_experiment_v1 (agent_feature_fix/common.py + readout_calib/calib.py hardcode that path).
The raw pkls are only needed to re-run tok_extract.py.

## How to run without the PC (cloud session or AIRCC)

```bash
RC=rclone   # AIRCC cycle4 has no rclone: fetch on a machine with the gdrive: remote and scp, or use a cloud session upload
W=$HOME/rz_data; mkdir -p $W/tokens $W/steps $W/inputs
$RC copy gdrive:hallucination_detection/cluster_results/realized_z_stability_v1/token_tables $W/tokens
$RC copy gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/steps $W/steps --include "STEPS_*_C.npz"
$RC copy gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/inputs $W/inputs --include "SPLIT.json" --include "prmbench_C_labels.json"
git fetch origin claude/project-thread-oayp5k && git checkout FETCH_HEAD -- results spectral_utils   # or a worktree of that branch
cd results/realized_z_stability_v1/token_level
RZ_W=$W python tl_eval.py final        # ~3 min CPU; FINAL_EVAL.json, compare with frozen/token_level/FINAL_EVAL.json
RZ_W=$W python tl_eval.py screen processbench
```
- The agent_feature_fix scripts (final_eval.py, pb_f1_gates.py) read W from readout_calib/calib.py, which is hardcoded to
  /mnt/user-data/uploads/hd_collection_data/ssl_one_experiment_v1. Put the same steps/ and inputs/ there, or edit that one line.
  They also need the synthetic V6-V8 STEPS files and SIDECAR_*_V6..V8.jsonl, which common.load_all loads (all in the Drive steps/ and inputs/ above).
- To rebuild the token tables, download the two raw pkls (2.1 GB) and run
  `python tok_extract.py <raw.pkl> $W/steps/STEPS_<bench>_C.npz $W/tokens/TOK_<bench>_C.npz` (about 1 h each on the PC, about 2-3 GB RAM). It stops if parity with STEPS fails.
- PB gold is tracked in git (results/prm_boost_processbench_v1/local/processbench_gold.json); the Drive copy is a backup.
