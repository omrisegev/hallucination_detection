#!/bin/bash
# S1 donors of one generator (RC_RUNBOOK section 4): GEN = a generator name of answers.json (common_rtq.sh READERS).
# LIMIT set = smoke (gen_donors.py --limit, output under donors_smoke/). Exit 85 = stopped before done: re-submit.
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@900
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
set -uo pipefail
: "${GEN:?}" "${RTQ_PKG:?}"
source $RTQ_PKG/aircc/common_rtq.sh
export HD_ROOT HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_CACHE_DIR=$S/pip_cache \
       PYTHONUSERBASE=/tmp/pyuserbase_${SLURM_JOB_ID} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$PYTHONUSERBASE"
MODEL=$(snapshot $(hub_of $GEN)) || exit 9
OUT=$W/donors${LIMIT:+_smoke}; mkdir -p $OUT
cd $HD_ROOT
echo "[donors] $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} on $(hostname) $GEN model $MODEL limit ${LIMIT:-none} $(date -u +%FT%TZ)"
python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
trap '[ -n "${CHILD:-}" ] && kill -TERM $CHILD' TERM
python -B $Q/gen_donors.py --answers $W/inputs/answers.json --generator $GEN --model $MODEL --out $OUT ${LIMIT:+--limit $LIMIT} &
CHILD=$!; wait $CHILD; rc=$?
if kill -0 $CHILD 2>/dev/null; then wait $CHILD; rc=$?; fi
echo "[donors] exit $rc $(date -u +%FT%TZ)"; exit $rc
