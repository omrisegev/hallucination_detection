#!/bin/bash
# Re-score check (Omri 2026-12-08 17:23 UTC): the training scorer score_batch.sh UNCHANGED, on the saved training targets
# of RUN (steps 31-40 and 41-50), with the model FIXED to that run's step-40 policy (recal40/RUN/scorer_model).
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/rl_p2lite_v1/logs/%x_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
#SBATCH --container-workdir=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
set -euo pipefail
: "${RUN:?}"
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4; B=$S/rl_p2lite_v1
export PYTHONUSERBASE=/tmp/pyuserbase_${SLURM_JOB_ID}; mkdir -p $PYTHONUSERBASE
python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl
export P2_CODE=$B/code P2_SCORER_MODEL=$B/recal40/$RUN/scorer_model P2_WORKERS=16
for W in ${WINDOWS:-31-40 41-50}; do
  D=$B/recal40/$RUN/rescore_train_$W
  [ -e $D/FLAGS.json ] && { echo "done $D"; continue; }
  [ -e $D ] && mv $D $D.partial_${SLURM_JOB_ID}_$(date +%s)
  python -B $B/code/recal40/rescore_build.py $B/runs/$RUN ${W%-*} ${W#*-} $D
  t0=$(date +%s); bash $B/code/score_batch.sh $D; echo "[rescore] $RUN $W $(( $(date +%s) - t0 )) s"
done
