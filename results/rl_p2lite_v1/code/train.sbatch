#!/bin/bash
# P2-lite training job (Omri approved 2026-12-06 20:31 UTC): verl 0.10 GRPO without std on Qwen3-4B-Base, VPPO setting
# (128 prompts x 8, lr 5e-7, no KL, clip 0.2, 4096 tokens, T=1, 4 optimizer steps per rollout batch), one B200.
# ARM in {grpo, mask, random}; SEED; STEPS (rollout batches); NAME (run folder); SAVE (1 = save the final checkpoint).
#SBATCH --gpus=1
#SBATCH -c 32
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@900
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/rl_p2lite_v1/logs/%x_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
#SBATCH --container-workdir=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
set -uo pipefail
: "${ARM:?}" "${SEED:?}" "${STEPS:?}" "${NAME:?}"
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
B=$S/rl_p2lite_v1; CODE=$B/code; V=$S/venvs/verl_vllm_20261205
OUT=$B/runs/$NAME; mkdir -p $OUT
echo "[job] $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} $(hostname) ARM=$ARM SEED=$SEED STEPS=$STEPS $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# container python for the frozen scorer chain (Stage-A environment)
export P2_PYUSERBASE=/tmp/pyuserbase_${SLURM_JOB_ID}; mkdir -p $P2_PYUSERBASE
PYTHONUSERBASE=$P2_PYUSERBASE python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl
export HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 \
       PYTHONNOUSERSITE=1 TMPDIR=/tmp RAY_TMPDIR=/tmp/ray_${SLURM_JOB_ID} TOKENIZERS_PARALLELISM=false RAY_num_server_call_thread=4 OMP_NUM_THREADS=8
export PYTHONPATH=$CODE:$B/pylib P2_CODE=$CODE P2_ARM=$ARM P2_SCORER=${SCORER:-current} P2_SEED=$SEED P2_OUT=$OUT P2_WORK=/tmp/p2work_${SLURM_JOB_ID} \
       P2_VENV_PYTHON=$V/bin/python P2_SCORER_GPU=0 VERL_FILE_LOGGER_PATH=$OUT/metrics.jsonl
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES   # set by Slurm; verl refuses them next to CUDA_VISIBLE_DEVICES
export RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1
MODEL=$(ls -d $S/hf_cache/hub/models--Qwen--Qwen3-4B-Base/snapshots/*); [ $(echo "$MODEL" | wc -l) = 1 ] || exit 2
SAVE_FREQ=-1; [ "${SAVE:-0}" = 1 ] && SAVE_FREQ=${CKPT_EVERY:-$STEPS}   # main runs: SAVE=1 CKPT_EVERY=20 (resume after preemption)
cd $CODE
$V/bin/python -u -m p2_main \
  data.train_files=$B/data/train.parquet data.val_files=$B/data/holdout.parquet \
  data.train_batch_size=${BATCH:-128} data.max_prompt_length=1024 data.max_response_length=${RESP:-4096} \
  data.filter_overlong_prompts=True data.truncation=error data.seed=$SEED data.dataloader_num_workers=4 \
  actor_rollout_ref.model.path=$MODEL "actor_rollout_ref.model.custom_chat_template='{{ messages[0][\"content\"] }}'" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.use_remove_padding=False actor_rollout_ref.model.use_fused_kernels=False \
  actor_rollout_ref.actor.optim.lr=5e-7 actor_rollout_ref.actor.optim.weight_decay=0.0 \
  actor_rollout_ref.actor.ppo_mini_batch_size=${MINI:-32} actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${MAXTOK:-8192} \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.seed=$SEED "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]" \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  actor_rollout_ref.rollout.seed=$SEED \
  algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=False algorithm.use_kl_in_reward=False \
  reward.custom_reward_function.path=$CODE/reward.py reward.custom_reward_function.name=compute_score \
  trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_training_steps=$STEPS trainer.save_freq=$SAVE_FREQ trainer.max_actor_ckpt_to_keep=1 \
  trainer.test_freq=-1 trainer.val_before_train=False "trainer.logger=[console,file]" \
  trainer.project_name=p2lite trainer.experiment_name=$NAME trainer.default_local_dir=$OUT/ckpt \
  trainer.resume_mode=auto ray_kwargs.ray_init.num_cpus=16 ${EXTRA:-} &
CHILD=$!
trap 'kill -TERM $CHILD 2>/dev/null' TERM
wait $CHILD; rc=$?
echo "[job] exit $rc $(date -u +%FT%TZ)"
exit $rc
