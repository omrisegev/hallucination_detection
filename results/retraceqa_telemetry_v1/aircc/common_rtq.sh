# Sourced by every step of the ReTraceQA telemetry run on AIRCC (RC_RUNBOOK.md), 2026-12-20.
# Mirrors code_syncal_soc_v1/aircc/common_soc.sh (Socratic external run of 2026-12-06, jobs 427203-05).
# Changes from it: frozen code = this branch's checkout ($HD_ROOT), inputs, one reader per job, the reader's tokenizer.
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4     # cycle4 workspace
R=$S/results; H=$S/hf_cache/hub
W=$R/retraceqa_telemetry_v1                      # every output of this run
HD_ROOT=$S/code_retraceqa_v1                     # frozen copy of branch claude/retraceqa-telemetry-2026-12-19 (CODE_COMMIT.txt)
Q=$HD_ROOT/results/retraceqa_telemetry_v1        # this run's scripts inside the frozen copy
X=$HD_ROOT/results/ssl_one_experiment_v1         # extract_steps.py, smoke_check.py, aircc/pb_graft.py, aircc/job_record.py
ACCT=cycle4_tau_averbuch_spot_prj; QOS=spot_700; PART=power-gpu
BANK_CODE=$S/code_thinkfix_bank_553de79          # same external builder as the Socratic run
PB_BUILD=$BANK_CODE/scripts/prm_boost_build_bank_external_v2.py
PB_MASK=$S/code_thinkfix_rescore_v1
PB_NAMES=$R/prm_boost_v1/bank_prm/FEATURES.npz
DIGIT_PY=$HD_ROOT/spectral_utils/digit_token_ids.py
BENCH=rtq

# reader | hub id of the snapshot | generator name in answers.json ('-' = not a generator)
READERS="Qwen2.5-1.5B-Instruct|Qwen/Qwen2.5-1.5B-Instruct|Qwen2.5-1.5B-Instruct
Qwen2.5-3B-Instruct|Qwen/Qwen2.5-3B-Instruct|Qwen2.5-3B-Instruct
Qwen2.5-7B-Instruct|Qwen/Qwen2.5-7B-Instruct|Qwen2.5-7B-Instruct
Llama-3.2-1B-Instruct|meta-llama/Llama-3.2-1B-Instruct|Llama-3.2-1B-Instruct
Llama-3.2-3B-Instruct|meta-llama/Llama-3.2-3B-Instruct|Llama-3.2-3B-Instruct
Llama-3.1-8B-Instruct|meta-llama/Llama-3.1-8B-Instruct|Llama-3.1-8B-Instruct
Phi-4-mini-instruct|microsoft/Phi-4-mini-instruct|Phi-4-mini-instruct
Qwen2.5-Math-7B-Instruct|Qwen/Qwen2.5-Math-7B-Instruct|-"

hub_of() { echo "$READERS" | awk -F'|' -v r="$1" '$1==r{print $2}'; }

snapshot() {   # exactly one cached snapshot directory of a hub id, or fail loudly
  local d=$H/models--${1//\//--}/snapshots n
  n=$(ls -1 "$d" 2>/dev/null | wc -l)
  [ "$n" = 1 ] || { echo "snapshot: $1 has $n snapshots under $d (need exactly 1)" >&2; return 1; }
  echo "$d/$(ls -1 "$d")"
}

input_args() {   # V -> driver input flag
  case "$1" in
    CR) echo "--answers $W/inputs/answers.json" ;;
    V3|V4|preC_V3|preC_V4) echo "--answers $W/inputs/rtq_$1_answers.json" ;;
    *) echo "bad V $1" >&2; return 1 ;;
  esac
}
