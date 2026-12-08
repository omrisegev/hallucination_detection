#!/bin/bash
# TAU recalibration diagnostic at step 40, login node (CPU, seconds), after recal_gen for RUN:
#   scorer_model/ = the step-40 weights (symlinks to models_step40/RUN, md5-verified copies) + the base tokenizer/config
#   files (as score_batch.sh does); telemetry/inputs/ = answers_C.json (= rollouts/answers.json, no context drop: the
#   scorer is the 4B policy itself) + V3/V4 by make_variants_vppo.py UNCHANGED (reads no label).
set -euo pipefail
RUN=${1:?RUN}; MRUN=${2:-$1}   # MRUN = the models_step40 run (differs only for a smoke dir)
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4; B=$S/rl_p2lite_v1; D=$B/recal40/$RUN
VC=$S/code_vppo_v1/results/vppo_first_error_v1; HD=$S/code_ssl_one_v1
BASE=$(ls -d $S/hf_cache/hub/models--Qwen--Qwen3-4B-Base/snapshots/*)
test -e $D/rollouts/ROLLOUT_REPORT.json
mkdir -p $D/scorer_model $D/telemetry
for f in $B/models_step40/$MRUN/*.safetensors $B/models_step40/$MRUN/model.safetensors.index.json; do ln -sfn $f $D/scorer_model/; done
for f in $BASE/*.json $BASE/*.txt; do case $(basename $f) in model.safetensors.index.json) ;; *) cp -L $f $D/scorer_model/ ;; esac; done
[ -e $D/telemetry/inputs/VARIANTS_VPPO_REPORT.json ] || python3 -B $VC/make_variants_vppo.py --answers $D/rollouts/answers.json \
    --ssl-one $HD/results/ssl_one_experiment_v1 --out $D/telemetry/inputs
for V in V3 V4; do [ -e $D/telemetry/inputs/SIDECAR_processbench_$V.jsonl ] || cp $D/telemetry/inputs/SIDECAR_vppo_$V.jsonl $D/telemetry/inputs/SIDECAR_processbench_$V.jsonl; done   # smoke_check reads this name (as in Stage A)
[ -e $D/telemetry/inputs/answers_C.json ] || cp $D/rollouts/answers.json $D/telemetry/inputs/answers_C.json
ls -la $D/scorer_model $D/telemetry/inputs
