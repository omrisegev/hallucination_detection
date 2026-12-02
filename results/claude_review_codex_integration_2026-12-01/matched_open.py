"""Label-free matched operating point: set each arm's tau so its share of opened answers equals SynCal's.
Then compare F1 with a question-group paired bootstrap. Opening share uses no labels."""
import sys, numpy as np
V = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
sys.path.insert(0, V)
from pbstats import pb_f1, paired_boot
z = np.load(f'{V}/processbench_arm_scores.npz', allow_pickle=False)
d = np.load('/Users/osegev/Desktop/hallucination_detection/results/ssl_feature_diagnostics_v1_2026-11-26/replay/processbench_dev.npz', allow_pickle=False)
off, lab, sub, grp = d['off'], d['lab'], d['sub'], d['group']
n = len(off) - 1
def first_pred(gap, s2, tau):
    m = gap & (s2 > tau); first = np.full(n, -1)
    for a, b, i in zip(off[:-1], off[1:], range(n)):
        k = np.flatnonzero(m[a:b])
        if k.size: first[i] = k[0]
    return first
def answer_max(gap, s2):  # an answer opens iff its max GAP-candidate global score exceeds tau
    mx = np.full(n, -np.inf)
    for a, b, i in zip(off[:-1], off[1:], range(n)):
        g = gap[a:b]
        if g.any(): mx[i] = s2[a:b][g].max()
    return mx
evalmask = z['fold'] == 'evaluation'
base = first_pred(z['syncal_gap'], z['syncal_s2'], float(z['syncal_tau']))
for panel, sel in (('full_dev', np.ones(n, bool)), ('evaluation', evalmask)):
    target = (base[sel] >= 0).mean()
    print(f'=== {panel}: n={sel.sum()}, SynCal open share={target:.4f}, SynCal F1={pb_f1(base[sel], lab[sel], sub[sel]):.2f}')
    for arm in ('step_position', 'step_and_token_position'):
        mx = answer_max(z[f'{arm}_gap'], z[f'{arm}_s2'])
        # tau chosen on the panel's own unlabeled answers to match the open share
        tau = np.quantile(mx[sel], 1 - target)
        p = first_pred(z[f'{arm}_gap'], z[f'{arm}_s2'], tau)
        e = lab[sel] >= 0
        dlt, ci, pnull = paired_boot(p[sel], base[sel], lab[sel], sub[sel], grp[sel])
        ex_a = int(((p[sel] == lab[sel]) & e).sum()); ex_b = int(((base[sel] == lab[sel]) & e).sum())
        cl_a = int(((p[sel] < 0) & ~e).sum()); cl_b = int(((base[sel] < 0) & ~e).sum())
        print(f'  {arm:24s} open={(p[sel]>=0).mean():.4f} F1={pb_f1(p[sel], lab[sel], sub[sel]):.2f}  dF1 vs SynCal={dlt:+.2f} CI[{ci[0]:+.2f},{ci[1]:+.2f}] P(d<=0)={pnull:.3f} | exact {ex_b}->{ex_a}, clean {cl_b}->{cl_a}')
