#!/bin/bash
# RC_RUNBOOK section 3 inside the job container (transformers of the wheelhouse, the real snapshots): cpu_gates.py for all
# 8 readers -> $W/gates/GATE_<reader>.json. The same gates passed on the PC (transformers 5.14, $W/gates_pc). CPU work;
# runs on the GPU partition only because the CPU partition queue is weeks long. No labels are read.
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
set -uo pipefail
: "${RTQ_PKG:?}"
source $RTQ_PKG/aircc/common_rtq.sh
export HD_ROOT HF_HOME=$S/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUSERBASE=/tmp/pyuserbase_${SLURM_JOB_ID}
mkdir -p "$PYTHONUSERBASE" $W/gates
cd $HD_ROOT
python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl
rc=0
while IFS='|' read -r reader hub gen; do
  M=$(snapshot $hub) || { rc=3; continue; }
  python -B $Q/aircc/cpu_gates.py --answers $W/inputs/answers.json --tokenizer $M --reader $reader --out $W/gates/GATE_$reader.json || rc=3
done <<< "$READERS"
echo "[gates] exit $rc"; exit $rc
