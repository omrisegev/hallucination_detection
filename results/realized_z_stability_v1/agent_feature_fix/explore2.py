from common import *
from scipy.stats import spearmanr
D = load_all()
gold = {g['uid']: g for g in json.load(open(GOLD))}
def fam(g):
    g = g.lower()
    return 'qmath' if 'math' in g and 'qwen' in g else ('llama' if 'llama' in g else ('qwen' if 'qwen' in g else 'other'))
def wsp(x, y, off, mask):
    v = []
    for a, b in zip(off[:-1], off[1:]):
        m = mask[a:b]
        if m.sum() >= 4 and np.std(x[a:b][m]) > 0 and np.std(y[a:b][m]) > 0: v.append(spearmanr(x[a:b][m], y[a:b][m])[0])
    return np.nanmean(v), len(v)
for bench in ('processbench', 'prmbench'):
    P, e = D[bench, 'C', 'dev']; fw = first_wrong(P); a = answer_index(P)
    ln = np.log(np.maximum(P.ntok, 1)); clean = (fw[a] < 0) | (P.pos < fw[a])
    groups = {'all': np.ones(P.n, bool)}
    if bench == 'processbench':
        fm = np.array([fam(gold[u]['generator']) for u in P.uids])
        for f in np.unique(fm): groups[f] = fm == f
    for gname, gm in groups.items():
        Q = P.subset(gm); fwq = first_wrong(Q); aq = answer_index(Q); lnq = np.log(np.maximum(Q.ntok, 1))
        cl = ((fwq[aq] < 0) | (Q.pos < fwq[aq])) & (Q.pos > 0)
        row = [bench, gname, Q.n, int((fwq >= 0).sum())]
        for c, nm in ((Q.hard[:, 2, 0], 'cs'), (Q.step5[:, 0], 'rz'), (Q.step5[:, 1], 'rd')):
            row += [nm, round(wsp(c, lnq, Q.off, cl)[0], 3), round(within_auc(c, Q.off, fwq), 3)]
        row += ['len_wauc', round(within_auc(lnq, Q.off, fwq), 3), 'pos_wauc', round(within_auc(Q.pos.astype(float), Q.off, fwq), 3)]
        print(*row)
