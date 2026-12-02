"""Which head carries the matched-open-share gain? Swap GAP candidates (within-answer head) and global score (gate head)."""
import sys, numpy as np
V = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
sys.path.insert(0, V)
from pbstats import pb_f1, paired_boot
z = np.load(f'{V}/processbench_arm_scores.npz', allow_pickle=False)
d = np.load('/Users/osegev/Desktop/hallucination_detection/results/ssl_feature_diagnostics_v1_2026-11-26/replay/processbench_dev.npz', allow_pickle=False)
off, lab, sub, grp = d['off'], d['lab'], d['sub'], d['group']; n = len(off) - 1
def run(gap, s2, target):
    mx = np.full(n, -np.inf)
    for a, b, i in zip(off[:-1], off[1:], range(n)):
        g = gap[a:b]
        if g.any(): mx[i] = s2[a:b][g].max()
    tau = np.quantile(mx, 1 - target)
    m = gap & (s2 > tau); p = np.full(n, -1)
    for a, b, i in zip(off[:-1], off[1:], range(n)):
        k = np.flatnonzero(m[a:b])
        if k.size: p[i] = k[0]
    return p
base = run(z['syncal_gap'], z['syncal_s2'], 0.6743)
e = lab >= 0
print('baseline SynCal reps at open .674: F1=%.2f exact=%d clean=%d' % (pb_f1(base, lab, sub), ((base==lab)&e).sum(), ((base<0)&~e).sum()))
for arm in ('step_position', 'step_and_token_position'):
    for name, gap, s2 in (('new GAP + old gate score', z[f'{arm}_gap'], z['syncal_s2']),
                          ('old GAP + new gate score', z['syncal_gap'], z[f'{arm}_s2']),
                          ('new GAP + new gate score', z[f'{arm}_gap'], z[f'{arm}_s2'])):
        p = run(gap, s2, 0.6743)
        dl, ci, pn = paired_boot(p, base, lab, sub, grp, draws=2000)
        print(f'{arm:24s} {name:26s} F1={pb_f1(p, lab, sub):.2f} d={dl:+.2f} CI[{ci[0]:+.2f},{ci[1]:+.2f}] exact={((p==lab)&e).sum()} clean={((p<0)&~e).sum()}')
# Answer-level gate quality: AUC of answer max-candidate score for "answer has an error"
from scipy.stats import rankdata
def auc(score, y):
    r = rankdata(score); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
for arm in ('syncal', 'step_position', 'step_and_token_position'):
    gap, s2 = z[f'{arm}_gap'], z[f'{arm}_s2']
    mx = np.array([s2[a:b][gap[a:b]].max() if gap[a:b].any() else -9 for a, b in zip(off[:-1], off[1:])])
    print(f'answer-level AUC (max global score over GAP candidates, error vs clean) {arm:24s} {auc(mx, e):.4f}')
