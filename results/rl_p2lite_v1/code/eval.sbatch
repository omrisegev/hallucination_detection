#!/bin/bash
# P2-lite holdout evaluation: eval_holdout.py on one model (HF dir, or 'base' = Qwen3-4B-Base), one B200.
# MODEL, OUT required; EVAL_ARGS optional (e.g. "--limit 50 --n 2" for a smoke).
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/rl_p2lite_v1/logs/%x_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
#SBATCH --container-workdir=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
set -euo pipefail
: "${MODEL:?}" "${OUT:?}"
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
B=$S/rl_p2lite_v1; CODE=$B/code; V=$S/venvs/verl_vllm_20261205
[ "$MODEL" = base ] && MODEL=$(ls -d $S/hf_cache/hub/models--Qwen--Qwen3-4B-Base/snapshots/*)
[ -e "$OUT" ] && { echo "exists: $OUT"; exit 0; }   # idempotent under requeue
echo "[eval] $SLURM_JOB_ID $(hostname) MODEL=$MODEL $(date -u +%FT%TZ)"
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1 TMPDIR=/tmp \
       PYTHONPATH=$CODE:$B/pylib OMP_NUM_THREADS=8
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
mkdir -p $(dirname $OUT)
cd $CODE
$V/bin/python -u eval_holdout.py "$MODEL" $B/data/holdout.parquet "$OUT.tmp" ${EVAL_ARGS:-}
mv "$OUT.tmp" "$OUT"
echo "[eval] done $(date -u +%FT%TZ)"
