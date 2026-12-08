#!/bin/bash
# TAU recalibration diagnostic at step 40 (Omri 2026-12-08 06:34 UTC), part 2: job_vppo_self.sbatch of Stage A with
# three changes only: (1) the scorer is the step-40 policy RUN (recal40/RUN/scorer_model: its weights + the base
# tokenizer/config files, as in score_batch.sh), on that policy's own rollouts and their V3/V4; (2) the PRM-reward
# independence check is skipped (no PRM rewards for these rollouts; the builder property was checked in Stage A);
# (3) the tokenizer path is the base snapshot. Driver, builders and extract_steps are unchanged. RECAL_RUN, BENCH, V required.
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@900
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/rl_p2lite_v1/logs/%x_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
set -uo pipefail
: "${BENCH:?}" "${V:?}"
: "${RECAL_RUN:?}"
source /shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/code_vppo_v1/results/vppo_first_error_v1/telemetry/common_vppo.sh
RECAL=$S/rl_p2lite_v1/recal40/$RECAL_RUN
W=$RECAL/telemetry
PB_C=$W/inputs/answers_C.json
PB_PRM_RAW=
MODEL=$RECAL/scorer_model
DRIVER_ARGS="--mode instruct --model $MODEL --prompt-style vppo_base --max-batch 1"
VC=$S/code_vppo_v1/results/vppo_first_error_v1
SELF_WRAP="python $VC/telemetry/vppo_self_driver.py --vppo-code $VC --rollouts $RECAL/rollouts/rollouts.jsonl --answers-files $W/inputs/answers_C.json $W/inputs/pb_V3_answers.json $W/inputs/pb_V4_answers.json --"
TOK_BASE=$(snapshot Qwen/Qwen3-4B-Base)/tokenizer.json
export HD_ROOT HF_HOME=$S/hf_cache HF_DATASETS_CACHE=$S/hf_cache/datasets HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       TRANSFORMERS_OFFLINE=1 PIP_CACHE_DIR=$S/pip_cache PYTHONUSERBASE=/tmp/pyuserbase_${SLURM_JOB_ID} \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$PYTHONUSERBASE"
T=${BENCH}_${V}; J=$W/jobs/$T; P=$W/pre/$T; RUN=$W/runs/$T; BK=$W/banks/$T
mkdir -p $J $P $W/runs $W/banks $W/steps
cd $HD_ROOT
echo "[job] $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} on $(hostname) $T $(date -u +%FT%TZ)"
python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl   # compute nodes are offline
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > $J/gpu.txt; cat $J/gpu.txt
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $J/gpumem.log; sleep 20; done ) &
MON=$!
CHILD=
trap '[ -n "$CHILD" ] && kill -TERM $CHILD' TERM
step() {   # name cmd...: run in the background so SIGTERM reaches python; record exit code + seconds
  local name=$1 t0=$(date +%s) rc; shift
  echo "[step] $name: $*"
  "$@" & CHILD=$!; wait $CHILD; rc=$?
  if kill -0 $CHILD 2>/dev/null; then wait $CHILD; rc=$?; fi
  CHILD=
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "$(date -u +%FT%TZ)" >> $J/steps.tsv
  echo "[step] $name exit $rc"; return $rc
}
finish() { kill $MON 2>/dev/null; python -B $X/aircc/job_record.py $W $BENCH $V $J; echo "[job] exit $1"; exit $1; }
drv() { $SELF_WRAP $DRIVER_ARGS "$@"; }

# 1. preflight + smoke (skipped when an earlier attempt of this job already passed it)
if [ ! -e $P/SMOKE_PASS ]; then
  PREC=C; case $V in V3|V4|V5|V6|V7|V8) PREC=preC_$V ;; esac
  step pre_C drv $(input_args $BENCH $PREC) --n-samples 12 --out $P/${BENCH}_C || finish 10
  if [ $V != C ]; then step pre_$V drv $(input_args $BENCH $V) --n-samples 12 --out $P/${BENCH}_$V || finish 11; fi
  step smoke python -B $X/smoke_check.py --runs $P --variants $W/inputs \
       --stored-readouts $HD_ROOT/data_export/readout_steps_sa_v1 --out $P/SMOKE.json ${PREFIX_TOL:+--prefix-tol $PREFIX_TOL} || finish 12
  if [ $BENCH = processbench ] && [ -n "$PB_PRM_RAW" ]; then   # FEATURES must not depend on the dummy rewards
    PC=$P/${BENCH}_C/external_telemetry.pkl
    step graft_zero python -B $X/aircc/pb_graft.py $PC $P/graft_zero.pkl || finish 13
    step graft_prm python -B $X/aircc/pb_graft.py $PC $P/graft_prm.pkl --rewards-from $PB_PRM_RAW || finish 13
    TOK=$TOK_BASE
    for g in zero prm; do
      [ -e $P/bank_$g/FEATURES.npz ] || { [ -e $P/bank_$g ] && mv $P/bank_$g $P/bank_${g}.partial_$SLURM_JOB_ID
        step bank_$g bash -c "cd $BANK_CODE && python -B $PB_BUILD --raw $P/graft_$g.pkl --mask-code $PB_MASK --names-from $PB_NAMES --tokenizer $TOK --out $P/bank_$g --workers 16" || finish 13; }
    done
    step reward_independence python -B -c "
import json, sys, numpy as np
a, b = np.load('$P/bank_zero/FEATURES.npz'), np.load('$P/bank_prm/FEATURES.npz')
same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
json.dump(dict(files=sorted(a.files), features_equal=bool(same)), open('$P/REWARD_INDEPENDENCE.json', 'w'))
print('REWARD INDEPENDENCE', 'PASS' if same else 'FAIL'); sys.exit(0 if same else 5)" || finish 14
  fi
  touch $P/SMOKE_PASS
fi

# 2. full run
step full drv $(input_args $BENCH $V) --out $RUN || finish 20
python -B -c "import json,sys; m=json.load(open('$RUN/manifest.json')); print('MANIFEST', m['status'], m['n_rows'], m['n_failed_rows']); sys.exit(0 if m['status']=='COMPLETE' and m['n_failed_rows']==0 else 1)" || finish 21

# 3. bank (frozen builders, unchanged)
RAW=$RUN/$(raw_name $BENCH); TOK=$TOK_BASE
if [ ! -e $BK/FEATURES.npz ]; then
  [ -e $BK ] && mv $BK $BK.partial_$SLURM_JOB_ID
  mkdir -p $BK
  if [ $BENCH = processbench ]; then
    step graft python -B $X/aircc/pb_graft.py $RAW $BK/grafted_zero_rewards.pkl || finish 30
    step bank bash -c "cd $BANK_CODE && python -B $PB_BUILD --raw $BK/grafted_zero_rewards.pkl --mask-code $PB_MASK --names-from $PB_NAMES --tokenizer $TOK --out $BK/builder --workers 16" || finish 31
    cp $BK/builder/FEATURES.npz $BK/FEATURES.npz.tmp && mv $BK/FEATURES.npz.tmp $BK/FEATURES.npz
  elif [ $V = C ]; then
    step bank bash -c "cd $BANK_CODE && DIGIT_TOKEN_IDS_PY=$PRMB_DIGITS python -B $PRMB_BUILD --raw $RAW --base $PRMB_BASE --mask-code $PRMB_MASK --tokenizer $TOK --out $BK/builder --workers 16" || finish 31
    cp $BK/builder/FEATURES.npz $BK/FEATURES.npz.tmp && mv $BK/FEATURES.npz.tmp $BK/FEATURES.npz
  else
    step bank_prepare python -B $X/aircc/prmb_variant_bank.py prepare $RAW $PRMB_FILL $PRMB_BASE $BK/builder_input.pkl $BK/MAP.json || finish 30
    step bank bash -c "cd $BANK_CODE && DIGIT_TOKEN_IDS_PY=$PRMB_DIGITS python -B $PRMB_BUILD --raw $BK/builder_input.pkl --base $PRMB_BASE --mask-code $PRMB_MASK --tokenizer $TOK --out $BK/builder --workers 16" || finish 31
    step bank_rename python -B $X/aircc/prmb_variant_bank.py rename $BK/builder/FEATURES.npz $BK/MAP.json $BK/FEATURES.npz.tmp.npz || finish 32
    mv $BK/FEATURES.npz.tmp.npz $BK/FEATURES.npz
  fi
fi

# 4. step table (gate: exact top10 == bank)
step extract python -B $X/extract_steps.py $RAW $BK/FEATURES.npz $W/steps/STEPS_$T.npz --workers 16 || finish 40
finish 0
