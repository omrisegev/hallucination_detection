#!/bin/bash
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/probe_rl_20261205/vllm_speed_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
#SBATCH --container-workdir=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
P=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/probe_rl_20261205; V=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/venvs/verl_vllm_20261205
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
export HF_HOME=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1 TMPDIR=/tmp
unset PYTHONPATH
$V/bin/python -c "import torch,vllm,verl;print('import ok', torch.__version__, torch.version.cuda, vllm.__version__, verl.__version__, torch.cuda.is_available())"
$V/bin/python -u $P/vllm_speed.py /shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/code_vppo_v1/results/vppo_first_error_v1 /shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/results/vppo_first_error_v1/inputs/prompts.jsonl $P/VLLM_SPEED_$SLURM_JOB_ID.json
