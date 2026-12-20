#!/bin/bash
# Rebuild V3/V4 STEPS (BASE parity gate + FIX) with the unchanged build_steps.py rule. Sequential, 3 workers.
set -e
cd /c/Users/omris/TAU/wt_seam/results/seam_mask_2026-12-20
TOK=/c/Users/DELL/.cache/huggingface/hub/models--Qwen--Qwen2.5-Math-7B-Instruct/snapshots/ef9926d75ab1d54532f6a30dd5e760355eb9aa4d/tokenizer.json
RUNS=/c/Users/omris/TAU/hd_collection_data/ssl_one_experiment_v1/rerun_v34_2026-11-30/runs
ST=../ssl_drop_energy_js_dev_v1_2026-11-26/inputs/steps
for b in processbench prmbench; do
  pk=external_telemetry.pkl; [ $b = prmbench ] && pk=prmbench_telemetry.pkl
  for v in V3 V4; do
    echo "== $b $v $(date)"
    python -B build_steps.py $b "$RUNS/${b}_$v/$pk" "$ST/STEPS_${b}_$v.npz" "steps/STEPS_${b}_${v}_FIX.npz" "$TOK" --workers 3 > "logs/build_${b}_${v}.log" 2>&1
    grep -m1 parity_status "logs/build_${b}_${v}.log"
  done
done
echo ALLDONE
