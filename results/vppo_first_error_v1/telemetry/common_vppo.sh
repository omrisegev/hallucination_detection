# VPPO first-error Stage A step 3 (2026-12-05): the ssl_one_experiment_v1 telemetry job on the VPPO rollouts.
# Only input/output paths change (RC_HANDOFF.md allows adapting common.sh paths); driver, builders and
# extract_steps.py are the frozen ones of $HD_ROOT. The rollouts are a ProcessBench-type answers file, so the
# job runs with BENCH=processbench; the step tables are copied to STEPS_vppo_<V>.npz afterwards.
source /shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/code_ssl_one_v1/results/ssl_one_experiment_v1/aircc/common.sh
W=$R/vppo_first_error_v1/telemetry                       # every telemetry output of this experiment
PB_C=$R/vppo_first_error_v1/rollouts/answers.json        # C = the parsed rollouts (uid, question, steps, group)
PB_PRM_RAW=$W/inputs/vppo_prm_rewards.pkl                 # arm-A PRM rewards, only for the reward-independence check
