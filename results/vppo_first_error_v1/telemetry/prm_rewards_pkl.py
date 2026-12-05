"""Arm-A PRM rewards of the VPPO rollouts in the raw-pkl shape pb_graft.py --rewards-from reads
({i: {idx, question, steps, rewards, native_labels}}). Used ONLY by the telemetry job's reward-independence check
(the bank's FEATURES must not depend on the grafted rewards). native_labels are placeholders (0); no label is read.
    python prm_rewards_pkl.py ANSWERS.json PRM_SCORES.json OUT.pkl"""
import json, os, pickle, sys
A, P, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
assert not os.path.exists(out), 'refuse to overwrite'
rows = {}
for r in A:
    rw = P[r['uid']]['rewards']
    assert len(rw) == len(r['steps']), r['uid']
    rows[len(rows)] = dict(idx=r['uid'], question=r['question'], steps=list(r['steps']), rewards=list(rw),
                           native_labels=[0] * len(rw))
pickle.dump(rows, open(out, 'xb'))
print('PRM REWARDS PKL', len(rows), 'rows ->', out)
