import sys, json, numpy as np
V = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
sys.path.insert(0, V)
from pbstats import pb_f1
z = np.load(f'{V}/processbench_arm_scores.npz', allow_pickle=False)
d = np.load('/Users/osegev/Desktop/hallucination_detection/results/ssl_feature_diagnostics_v1_2026-11-26/replay/processbench_dev.npz', allow_pickle=False)
assert np.array_equal(z['uids'], d['uids']) and np.array_equal(z['off'], d['off'])
off, lab, sub, grp = d['off'], d['lab'], d['sub'], d['group']
n = len(off) - 1
starts = off[:-1]
def first_pred(gap, s2, tau):
    m = gap & (s2 > tau)
    pred = np.full(n, -1)
    idx = np.flatnonzero(m)
    a = np.searchsorted(off, idx, side='right') - 1
    # first flagged per answer
    first = np.full(n, -1); seen = np.zeros(n, bool)
    for i, j in zip(a, idx):
        if not seen[i]: first[i] = j - off[i]; seen[i] = True
    return first
def curve(arm, mask=None):
    s1, s2, gap = z[f'{arm}_s1'], z[f'{arm}_s2'], z[f'{arm}_gap']
    # candidate taus: quantiles of s2 over GAP-flagged steps
    cand = np.quantile(s2[gap], np.linspace(0, 1, 401))
    rows = []
    sel = np.ones(n, bool) if mask is None else mask
    for t in cand:
        p = first_pred(gap, s2, t)
        f = pb_f1(p[sel], lab[sel], sub[sel])
        e = lab[sel] >= 0
        rows.append((t, f, (p[sel] >= 0).mean(), ((p[sel] == lab[sel]) & e).sum(), ((p[sel] < 0) & ~e).sum()))
    return np.array(rows)
arms = ['syncal', 'original_recalibrated', 'step_position', 'step_and_token_position']
evalmask = z['fold'] == 'evaluation'
res = {}
for panel, mask in (('full_dev', None), ('evaluation', evalmask)):
    print(f'=== ProcessBench {panel}  n={n if mask is None else int(mask.sum())}  true error share={(lab[(mask if mask is not None else slice(None))]>=0).mean():.3f}')
    print(f'{"arm":26s} {"calibrated":>22s} | {"oracle-max F1":>14s} {"at open":>8s} | F1 @open .60  .646  .674  .72  .78')
    for arm in arms:
        c = curve(arm, mask)
        if arm == 'syncal': tcal = float(z['syncal_tau'])
        else: tcal = float(z[f'{arm}_tau_full' if panel == 'full_dev' else f'{arm}_tau_eval'])
        sel = np.ones(n, bool) if mask is None else mask
        pc = first_pred(z[f'{arm}_gap'], z[f'{arm}_s2'], tcal)
        fcal = pb_f1(pc[sel], lab[sel], sub[sel]); ocal = (pc[sel] >= 0).mean()
        k = c[:, 1].argmax()
        at = []
        for q in (0.60, 0.646, 0.674, 0.72, 0.78):
            j = np.abs(c[:, 2] - q).argmin(); at.append(c[j, 1])
        print(f'{arm:26s} F1={fcal:5.2f} open={ocal:.3f} | {c[k,1]:14.2f} {c[k,2]:8.3f} | ' + '  '.join(f'{x:5.2f}' for x in at))
        res[(panel, arm)] = c
np.save(f'{V}/pb_curves.npy', {f'{k[0]}|{k[1]}': v for k, v in res.items()}, allow_pickle=True)
