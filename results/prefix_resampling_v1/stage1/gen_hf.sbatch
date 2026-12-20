#!/bin/bash
# Prefix resampling v1 (PREREG + A1-A3): gen_prefix_hf.py (HF transformers, sdpa: the telemetry stack) on one shard, one B200. Env: SHARD, NSH, OUTD; GEN_ARGS optional (--limit 20 for smoke).
# Same container + vLLM venv pattern as rl_p2lite_v1/code/eval.sbatch. Resumes from shard_<i>.pkl; SIGTERM -> checkpoint -> exit 85.
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@600
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/prefix_resampling_v1/logs/%x_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
#SBATCH --container-workdir=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
set -uo pipefail
: "${SHARD:?}" "${NSH:?}" "${OUTD:?}"
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
B=$S/prefix_resampling_v1; CODE=$B/code
MODEL=$S/hf_cache/hub/models--Qwen--Qwen2.5-Math-7B-Instruct/snapshots/ef9926d75ab1d54532f6a30dd5e760355eb9aa4d
echo "[gen] $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} $(hostname) shard $SHARD/$NSH $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=/tmp OMP_NUM_THREADS=8 \
       PIP_CACHE_DIR=$S/pip_cache PYTHONUSERBASE=/tmp/pyuserbase_${SLURM_JOB_ID} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$PYTHONUSERBASE"
python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl   # same transformers as the telemetry jobs (compute nodes offline)
python -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
mkdir -p $OUTD
cd $CODE
python -u gen_prefix_hf.py --input $CODE/gen_input_pbdev.jsonl --model $MODEL --out $OUTD \
    --shard $SHARD --n-shards $NSH ${GEN_ARGS:-} &
CHILD=$!
trap 'kill -TERM $CHILD' TERM
wait $CHILD; rc=$?
if kill -0 $CHILD 2>/dev/null; then wait $CHILD; rc=$?; fi
echo "[gen] exit $rc $(date -u +%FT%TZ)"
exit $rc
