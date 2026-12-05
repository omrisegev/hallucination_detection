#!/bin/bash
# VPPO first-error Stage A (2026-12-05): MODE=smoke|mcsmoke|rollouts|rolshard|prm|mc (rolshard/mc: SHARD, NSH). Code: ws_c4/code_vppo_v1 (commit in COMMIT).
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/logs/%x_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
#SBATCH --container-workdir=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
set -uo pipefail
: "${MODE:?}"
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4; W=$S/results/vppo_first_error_v1
C=$S/code_vppo_v1/results/vppo_first_error_v1
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       PYTHONUSERBASE=/tmp/pyub_${SLURM_JOB_ID} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p $PYTHONUSERBASE $W/jobs
J=$W/jobs/${MODE}_${SLURM_JOB_ID}; mkdir -p $J
echo "[job] $SLURM_JOB_ID $MODE on $(hostname) $(date -u +%FT%TZ) code $(cat $S/code_vppo_v1/COMMIT)"
python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl
MV=$S/wheelhouse/vppo_mathverify_20261205
python -m pip install -q --user --no-deps $MV/math_verify-*.whl $MV/latex2sympy2_extended-*.whl $MV/antlr4_python3_runtime-*.whl
python -c "import sympy" 2>/dev/null || python -m pip install -q --user --no-deps $MV/sympy-*.whl $MV/mpmath-*.whl
cd $C
python -c "import transformers, sympy, math_verify, torch; from vppo_common import grader_name; print('env', transformers.__version__, torch.__version__, sympy.__version__, grader_name())" 2>&1 | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee $J/gpu.txt
step() { local n=$1 t0=$(date +%s); shift; echo "[step] $n: $*"; "$@"; local rc=$?
  printf '%s\t%s\t%s\n' "$n" "$rc" "$(( $(date +%s) - t0 ))" | tee -a $J/TIMINGS.tsv; return $rc; }
case $MODE in
  smoke)
    O=$W/smoke; mkdir -p $O/prm $O/mc
    step rollouts python -B gen_rollouts.py --prompts $W/inputs/prompts.jsonl --limit 4 --g 8 --out $O/rollouts || exit 10
    step prm python -B prm_score.py --answers $O/rollouts/answers.json --out $O/prm/PRM_SCORES.json || exit 11
    step mc python -B mc_reference.py --rollouts $O/rollouts --limit 3 --out $O/mc/MC_REFERENCE.json || exit 12
    cp $J/TIMINGS.tsv $O/TIMINGS.tsv ;;
  mcsmoke)
    O=$W/smoke; mkdir -p $O/mc_all
    step mc_all python -B mc_reference.py --rollouts $O/rollouts --limit 21 --out $O/mc_all/MC_REFERENCE.json || exit 12
    cp $J/TIMINGS.tsv $O/TIMINGS_mc_all.tsv ;;
  rollouts)   # full rollouts (300 prompts x 8) then arm A PRM scores
    mkdir -p $W/prm
    [ -e $W/rollouts/answers.json ] || { step rollouts python -B gen_rollouts.py --prompts $W/inputs/prompts.jsonl --g 8 --out $W/rollouts || exit 10; }
    step prm python -B prm_score.py --answers $W/rollouts/answers.json --out $W/prm/PRM_SCORES.json || exit 11 ;;
  rolshard)   # one prompt shard of the full rollouts (merge + PRM in MODE=prm)
    : "${SHARD:?}" "${NSH:?}"; mkdir -p $W/rollout_shards
    step rollouts_$SHARD python -B gen_rollouts.py --prompts $W/inputs/prompts.jsonl --g 8 --shard $SHARD --nshards $NSH --out $W/rollout_shards/s$SHARD || exit 10 ;;
  prm)        # merge the NSH prompt shards into $W/rollouts, then arm A PRM scores
    : "${NSH:?}"; mkdir -p $W/prm
    [ -e $W/rollouts/answers.json ] || { step merge python -B merge_rollouts.py --prompts $W/inputs/prompts.jsonl --out $W/rollouts $(for i in $(seq 0 $((NSH-1))); do echo $W/rollout_shards/s$i; done) || exit 13; }
    step prm python -B prm_score.py --answers $W/rollouts/answers.json --out $W/prm/PRM_SCORES.json || exit 11 ;;
  mc)         # one MC shard: SHARD in 0..NSH-1 (whole question groups per shard)
    : "${SHARD:?}" "${NSH:?}"; mkdir -p $W/mc/shards
    step mc_$SHARD python -B mc_reference.py --rollouts $W/rollouts --shard $SHARD --nshards $NSH --out $W/mc/shards/MC_shard_$SHARD.json || exit 12 ;;
  *) echo "MODE $MODE unknown"; exit 2 ;;
esac
echo "[job] done $(date -u +%FT%TZ)"
