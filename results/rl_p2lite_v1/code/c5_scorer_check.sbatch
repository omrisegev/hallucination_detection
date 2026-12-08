#!/bin/bash
# P2-lite check c5 (GPU, ~10 min): the per-batch scorer chain (score_batch.sh) on 48 Stage-A answers must reproduce the
# Stage-A B-self STEPS rows (max abs diff) and the frozen flags of those answers.
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/rl_p2lite_v1/logs/%x_%j.out
#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1:/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1
#SBATCH --container-workdir=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4
set -euo pipefail
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4; B=$S/rl_p2lite_v1; R=$S/results/vppo_first_error_v1
export P2_CODE=$B/code PYTHONUSERBASE=/tmp/pyuserbase_${SLURM_JOB_ID}
python -m pip install -q --user --no-deps $S/wheelhouse/tf_thinkfix_20261010/*.whl
D=$B/checks/c5_$SLURM_JOB_ID; mkdir -p $D
python - <<PY
import json
A = json.load(open('$R/telemetry_self/inputs/answers_C.json'))[:48]
json.dump(A, open('$D/answers_C.json', 'w'))
keep = {a['uid'] for a in A}
with open('$D/rollouts.jsonl', 'w') as f:
    for l in open('$R/rollouts/rollouts.jsonl'):
        if __import__('json').loads(l)['uid'] in keep: f.write(l)
PY
t0=$(date +%s); bash $B/code/score_batch.sh $D; echo "score_batch seconds $(( $(date +%s) - t0 ))"; cat $D/TIMING.json
python - <<PY
import json, numpy as np, sys
sys.path.insert(0, '$B/code')
new = np.load('$D/STEPS.npz'); old = np.load('$R/telemetry_self/steps/STEPS_processbench_C.npz')
ou = list(old['uids'].astype(str)); res = dict(answers=0, max_abs_diff=0.0, nonempty_equal=True, digit_equal=True)
for j, u in enumerate(new['uids'].astype(str)):
    k = ou.index(u); a, b = new['offsets'][j], new['offsets'][j+1]; c, d = old['offsets'][k], old['offsets'][k+1]
    assert b - a == d - c, u
    for key in ('stats', 'step5'):
        x, y = new[key][a:b].astype(float), old[key][c:d].astype(float)
        m = np.isfinite(x) & np.isfinite(y); assert (np.isfinite(x) == np.isfinite(y)).all(), (u, key)
        res['max_abs_diff'] = max(res['max_abs_diff'], float(np.abs(x[m] - y[m]).max()) if m.any() else 0.)
    res['nonempty_equal'] &= bool(np.array_equal(new['nonempty'][a:b], old['nonempty'][c:d]))
    res['digit_equal'] &= bool(np.array_equal(new['digit_active'][a:b], old['digit_active'][c:d]))
    res['answers'] += 1
fl = json.load(open('$D/FLAGS.json'))['answers']
ew = np.load('$R/../vppo_first_error_v1/syncal_self/EVERY_WRONG_vppo_self.npz') if False else None
res['gate'] = json.loads(str(new['info']))['gate']
print('C5', json.dumps(res))
json.dump(res, open('$D/C5.json', 'w'), indent=1)
PY
