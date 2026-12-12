#!/bin/bash
# TAU recalibration diagnostic at step 40 (Omri 2026-12-08 06:34 UTC "לבדוק כיול ב-40"), part 1: the Stage-A rollouts
# (gen_rollouts.py UNCHANGED: 300 Stage-A prompts, g=8, T=1.0, top_p=1.0, max_new=4096, seed 0) from a step-40 policy.
# Deviation from Stage A: vLLM backend (Stage A used HF generate). RUN required; EXTRA optional (smoke: "--limit 4 --g 2").
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/rl_p2lite_v1/logs/%x_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
#SBATCH --container-workdir=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
set -euo pipefail
: "${RUN:?}"   # MSTEP=models_step80 for the step-80 error-type check (2026-12-10); default unchanged
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
B=$S/rl_p2lite_v1; V=$S/venvs/verl_vllm_20261205; VC=$S/code_vppo_v1/results/vppo_first_error_v1
OUT=${OUT:-$B/recal40/$RUN/rollouts}
[ -e $OUT/ROLLOUT_REPORT.json ] && { echo "done: $OUT"; exit 0; }
[ -e $OUT ] && mv $OUT $OUT.partial_${SLURM_JOB_ID}_$(date +%s)   # gen_rollouts refuses to overwrite
echo "[gen] $SLURM_JOB_ID $(hostname) RUN=$RUN $(date -u +%FT%TZ)"
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1 TMPDIR=/tmp \
       PYTHONPATH=$B/pylib OMP_NUM_THREADS=8
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
mkdir -p $(dirname $OUT)
$V/bin/python -u $VC/gen_rollouts.py --prompts $S/results/vppo_first_error_v1/inputs/prompts.jsonl \
    --model $B/${MSTEP:-models_step40}/$RUN --g 8 --temperature 1.0 --top-p 1.0 --max-new 4096 --seed 0 --backend vllm \
    --out $OUT ${EXTRA:-}
echo "[gen] done $(date -u +%FT%TZ)"
