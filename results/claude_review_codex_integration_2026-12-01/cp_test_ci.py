"""Paired question-group bootstrap for change point alone vs SynCal on the PB test side (frozen flags of
results/ssl_pb_change_point_fallback_holdout_2026-11-30). Independent F1 implementation (pbstats.py)."""
import os, sys, json, numpy as np
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
from pbstats import first_flag, pb_f1, paired_boot
R = os.path.join(V, '..')
gold = {r['uid']: r for r in json.load(open(os.path.join(R, 'prm_boost_processbench_v1/local/processbench_gold.json')))}
z = np.load(os.path.join(R, 'ssl_pb_change_point_fallback_holdout_2026-11-30/FROZEN_FLAGS.npz'))
uids, off, grp = z['uids'], z['offsets'], z['group']
lab = np.array([gold[u]['label'] for u in uids]); sub = np.array([gold[u]['subset'] for u in uids])
preds = {k: first_flag(z[k], off) for k in ('syncal', 'change_point_alone', 'change_point_anchor_ema', 'positive_jump_fallback')}
e = lab >= 0
for k, p in preds.items():
    print(f'{k:26s} F1={pb_f1(p, lab, sub):.3f} exact={int((e & (p == lab)).sum())} clean_ok={int((~e & (p < 0)).sum())}')
cp, sy = preds['change_point_alone'], preds['syncal']
d, ci, pnull = paired_boot(cp, sy, lab, sub, grp)
resc, lost = e & (cp == lab) & (sy != lab), e & (sy == lab) & (cp != lab)
print(f'change_point_alone - syncal: dF1={d:+.3f} 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}] P(d<=0)={pnull:.4f}; changed={int((cp != sy).sum())} rescued={int(resc.sum())} lost={int(lost.sum())}')
print('rescued by gold step (0..9+):', np.bincount(np.minimum(lab[resc], 9), minlength=10).tolist())
print('lost by gold step    (0..9+):', np.bincount(np.minimum(lab[lost], 9), minlength=10).tolist())
