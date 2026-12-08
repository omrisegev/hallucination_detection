#!/bin/bash
# P2-lite scorer for one batch (recipe GRPO-maskfb-syncal-simple-{current,frozen}-v1): the FROZEN Stage-A B-self telemetry chain,
# unchanged (vppo_self_driver.py -> pb_graft.py -> frozen PB bank builder -> extract_steps.py), then frozen_apply.py
# with the Stage-A B-self PARAMS and TAU. Scorer = Qwen3-4B-Base (the starting policy, frozen).
# Runs with the CONTAINER python (the Stage-A environment), not the verl venv.
# bash score_batch.sh DIR      (DIR has rollouts.jsonl and answers_C.json; writes DIR/FLAGS.json)
set -euo pipefail
DIR=$1
source /shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/code_ssl_one_v1/results/ssl_one_experiment_v1/aircc/common.sh
P2=${P2_CODE:?}
VC=$S/code_vppo_v1/results/vppo_first_error_v1
MODEL=${P2_SCORER_MODEL:-Qwen/Qwen3-4B-Base}   # current-policy scorer: the step's exported actor weights
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TOK=$(snapshot Qwen/Qwen3-4B-Base)/tokenizer.json   # same tokenizer for every policy
if [ -n "${P2_SCORER_MODEL:-}" ]; then
  # exported weights (bf16 safetensors + index) are kept; tokenizer/config files come from the base snapshot: the
  # architecture and tokenizer never change in training, and the Stage-A transformers cannot read the 5.x formats
  BASE=$(snapshot Qwen/Qwen3-4B-Base)
  ls $MODEL/*.safetensors $MODEL/model.safetensors.index.json > /dev/null
  for f in $BASE/*.json $BASE/*.txt; do case $(basename $f) in model.safetensors.index.json) ;; *) cp -L $f $MODEL/ ;; esac; done
fi
RUN=$DIR/run; BK=$DIR/bank
t0=$(date +%s)
( cd $HD_ROOT && python $VC/telemetry/vppo_self_driver.py --vppo-code $VC --rollouts $DIR/rollouts.jsonl \
    --answers-files $DIR/answers_C.json -- --mode instruct --model $MODEL --prompt-style vppo_base --max-batch 1 \
    --answers $DIR/answers_C.json --out $RUN ) > $DIR/driver.log 2>&1
python -B -c "import json,sys; m=json.load(open('$RUN/manifest.json')); sys.exit(0 if m['status']=='COMPLETE' and m['n_failed_rows']==0 else 1)"
t1=$(date +%s)
mkdir -p $BK
python -B $X/aircc/pb_graft.py $RUN/external_telemetry.pkl $BK/grafted_zero_rewards.pkl > $DIR/bank.log 2>&1
( cd $BANK_CODE && python -B $PB_BUILD --raw $BK/grafted_zero_rewards.pkl --mask-code $PB_MASK --names-from $PB_NAMES \
    --tokenizer $TOK --out $BK/builder --workers ${P2_WORKERS:-16} ) >> $DIR/bank.log 2>&1
t2=$(date +%s)
set +e; python -B $X/extract_steps.py $RUN/external_telemetry.pkl $BK/builder/FEATURES.npz $DIR/STEPS.npz --workers ${P2_WORKERS:-16} > $DIR/extract.log 2>&1; rc=$?; set -e
[ $rc = 0 ] || [ $rc = 3 ] || { echo "extract_steps exit $rc"; exit 4; }   # 3 = gate above 1e-6; frozen_apply enforces 2e-6
python -B $P2/frozen_apply.py --recipe-dir $P2/frozen/cgcp --params $P2/frozen/PARAMS_vppo_self.npz \
    --tau $(python -c "import json;print(repr(json.load(open('$P2/frozen/RUN_vppo_self.json'))['TAU']))") \
    --steps $DIR/STEPS.npz --out $DIR/FLAGS.json --gate-tol 2e-6 > $DIR/apply.log 2>&1
t3=$(date +%s)
echo "{\"driver_s\": $((t1-t0)), \"bank_s\": $((t2-t1)), \"extract_apply_s\": $((t3-t2)), \"extract_rc\": $rc}" > $DIR/TIMING.json
rm -f $BK/grafted_zero_rewards.pkl
