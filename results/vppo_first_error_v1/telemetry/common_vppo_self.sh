# VPPO arm B-self (recipe vppo_self_v1, Omri 2026-12-05 21:37 UTC): the policy Qwen3-4B-Base scores its own rollouts and
# V3/V4 teacher-forced with the VPPO base prompt (vppo_self_driver.py patches only the prompt and the chain joiner of the
# frozen driver). Same inputs (context-drop applied) and the same builders and extract_steps as the external arm.
source /shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/code_vppo_v1/results/vppo_first_error_v1/telemetry/common_vppo.sh
W=$R/vppo_first_error_v1/telemetry_self
PB_C=$W/inputs/answers_C.json
PB_PRM_RAW=$W/inputs/vppo_prm_rewards.pkl
MODEL=Qwen/Qwen3-4B-Base
DRIVER_ARGS="--mode instruct --model $MODEL --prompt-style vppo_base --max-batch 1"
VC=$S/code_vppo_v1/results/vppo_first_error_v1
SELF_WRAP="python $VC/telemetry/vppo_self_driver.py --vppo-code $VC --rollouts $R/vppo_first_error_v1/rollouts/rollouts.jsonl --answers-files $W/inputs/answers_C.json $W/inputs/pb_V3_answers.json $W/inputs/pb_V4_answers.json --"
