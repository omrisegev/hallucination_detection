#!/bin/bash
# One reader of the ReTraceQA telemetry run (RC_RUNBOOK section 6): READER (common_rtq.sh READERS), VS (default "CR V3 V4").
# Copy of code_syncal_soc_v1/aircc/job_soc.sbatch (Socratic run 2026-12-06); changes: one reader per job, all its
# conditions in sequence, --prompt-style chat_system, the reader's tokenizer for the bank, ReTraceQA inputs, and
#   - smoke = smoke_rtq.py (schema + finite + S1 + S2 equal prefix; no stored readouts exist for ReTraceQA)
#   - reward independence: bank of the 12 CR preflight rows with zero rewards == with rewards 1.0 (no PRM run exists)
#   1. preflight 12 rows of CR (+ preC_V / V for each V in VS) -> smoke_rtq.py; then reward independence
#   2. per V: full run -> manifest check -> zero-reward graft + external bank builder v2 -> extract_steps.py (GATE PASS)
# Steps are idempotent: re-submitting the same READER resumes (driver resume from --out; SMOKE_PASS; bank kept).
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@900
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
set -uo pipefail
: "${READER:?}" "${RTQ_PKG:?}"
VS=${VS:-CR+V3+V4}; VS=${VS//+/ }
source $RTQ_PKG/aircc/common_rtq.sh
export HD_ROOT HF_HOME=$S/hf_cache HF_DATASETS_CACHE=$S/hf_cache/datasets HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       TRANSFORMERS_OFFLINE=1 PIP_CACHE_DIR=$S/pip_cache PYTHONUSERBASE=/tmp/pyuserbase_${SLURM_JOB_ID} \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$PYTHONUSERBASE"
HUB=$(hub_of $READER); MODEL=$(snapshot $HUB) || exit 9; TOK=$MODEL/tokenizer.json
J=$W/jobs/$READER; P=$W/pre/$READER
mkdir -p $J $P $W/runs $W/banks $W/steps
cd $HD_ROOT
echo "[job] $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} on $(hostname) $READER [$VS] model $MODEL $(date -u +%FT%TZ)"
python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl   # compute nodes are offline
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > $J/gpu.txt; cat $J/gpu.txt
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $J/gpumem.log; sleep 20; done ) &
MON=$!
CHILD=
trap '[ -n "$CHILD" ] && kill -TERM $CHILD' TERM
step() {
  local name=$1 t0=$(date +%s) rc; shift
  echo "[step] $name: $*"
  "$@" & CHILD=$!; wait $CHILD; rc=$?
  if kill -0 $CHILD 2>/dev/null; then wait $CHILD; rc=$?; fi
  CHILD=
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "$(date -u +%FT%TZ)" >> $J/steps.tsv
  echo "[step] $name exit $rc"; return $rc
}
record() { for V in $VS; do python -B $X/aircc/job_record.py $W $READER $V $J; done; }
finish() { kill $MON 2>/dev/null; record; echo "[job] exit $1"; exit $1; }
drv() { python cluster/run_prmbench_prm_telemetry.py --mode instruct --model $MODEL --prompt-style chat_system --max-batch 1 --logprob-top-k 50 "$@"; }
build() {   # graft.pkl out_dir: the frozen external builder v2, unchanged, with this reader's tokenizer
  bash -c "cd $BANK_CODE && DIGIT_TOKEN_IDS_PY=$DIGIT_PY python -B $PB_BUILD --raw $1 --mask-code $PB_MASK --names-from $PB_NAMES --tokenizer $TOK --out $2 --workers 16"
}
for V in $VS; do case $V in V3|V4)
  for f in $W/inputs/rtq_${V}_answers.json $W/inputs/rtq_preC_${V}_answers.json $W/inputs/SIDECAR_$V.jsonl; do
    test -s $f || { echo "missing $f (make_variants_rtq.py)"; finish 8; }
  done ;; esac; done

# 1. preflight + smoke + reward independence
if [ ! -e $P/SMOKE_PASS ]; then
  step pre_C drv $(input_args CR) --n-samples 12 --out $P/rtq_C || finish 10
  for V in $VS; do case $V in V3|V4)
    step pre_preC_$V drv $(input_args preC_$V) --n-samples 12 --out $P/rtq_preC_$V || finish 11
    step pre_$V drv $(input_args $V) --n-samples 12 --out $P/rtq_$V || finish 11 ;; esac; done
  step smoke python -B $Q/aircc/smoke_rtq.py --runs $P --variants $W/inputs --out $P/SMOKE.json ${PREFIX_TOL:+--prefix-tol $PREFIX_TOL} || finish 12
  PC=$P/rtq_C/external_telemetry.pkl
  step graft_zero python -B $X/aircc/pb_graft.py $PC $P/graft_zero.pkl || finish 13
  step graft_one python -B -c "
import pickle, os
d = pickle.load(open('$P/graft_zero.pkl', 'rb'))
for e in d.values():
    if 'failure' not in e: e['rewards'] = [1.0] * len(e['rewards']); e['native_labels'] = [1] * len(e['native_labels'])
pickle.dump(d, open('$P/graft_one.pkl.tmp', 'wb')); os.replace('$P/graft_one.pkl.tmp', '$P/graft_one.pkl'); print('GRAFT one')" || finish 13
  for g in zero one; do
    [ -e $P/bank_$g/FEATURES.npz ] || { [ -e $P/bank_$g ] && mv $P/bank_$g $P/bank_${g}.partial_$SLURM_JOB_ID
      step bank_$g build $P/graft_$g.pkl $P/bank_$g || finish 13; }
  done
  step reward_independence python -B -c "
import json, sys, numpy as np
a, b = np.load('$P/bank_zero/FEATURES.npz'), np.load('$P/bank_one/FEATURES.npz')
same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
json.dump(dict(files=sorted(a.files), features_equal=bool(same)), open('$P/REWARD_INDEPENDENCE.json', 'w'))
print('REWARD INDEPENDENCE', 'PASS' if same else 'FAIL'); sys.exit(0 if same else 5)" || finish 14
  touch $P/SMOKE_PASS
fi

# 2. per condition: full run, bank, step table
for V in $VS; do
  T=${READER}_$V; RUN=$W/runs/$T; BK=$W/banks/$T
  if [ ! -e $W/steps/STEPS_$T.npz ]; then
    step full_$V drv $(input_args $V) --out $RUN || finish 20
    python -B -c "
import json,sys; m=json.load(open('$RUN/manifest.json')); f=m.get('failed_rows') or {}
bad=[k for k,v in f.items() if (v if isinstance(v,str) else v.get('failure','?'))!='context_overflow']
print('MANIFEST', '$T', m['status'], m['n_rows'], m['n_failed_rows'], 'non-overflow failures', len(bad)); sys.exit(0 if m['status'].startswith('COMPLETE') and not bad else 1)" || finish 21
    RAW=$RUN/external_telemetry.pkl
    if [ ! -e $BK/FEATURES.npz ]; then
      [ -e $BK ] && mv $BK $BK.partial_$SLURM_JOB_ID
      mkdir -p $BK
      step graft_$V python -B $X/aircc/pb_graft.py $RAW $BK/grafted_zero_rewards.pkl || finish 30
      step bank_$V build $BK/grafted_zero_rewards.pkl $BK/builder || finish 31
      cp $BK/builder/FEATURES.npz $BK/FEATURES.npz.tmp && mv $BK/FEATURES.npz.tmp $BK/FEATURES.npz
    fi
    step extract_$V python -B $X/extract_steps.py $RAW $BK/FEATURES.npz $W/steps/STEPS_$T.npz.tmp.npz --workers 16 ${GATE_REL:+--gate-rel} || finish 40
    mv $W/steps/STEPS_$T.npz.tmp.npz $W/steps/STEPS_$T.npz
  fi
done
finish 0
