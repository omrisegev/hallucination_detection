from common import *
def within_auc(x, P, mode='prior'):
    """PRMB: wrong vs non-wrong within answer. PB: first error vs earlier ('prior'), vs later ('later'), vs all others ('all')."""
    v = []
    for j, (a, b) in enumerate(zip(P.off[:-1], P.off[1:])):
        if P.bench == 'processbench':
            e = P.lab[j]
            if e < 0: continue
            idx = {'prior': np.arange(0, e + 1), 'later': np.arange(e, b - a), 'all': np.arange(0, b - a)}[mode]
            if len(idx) < 2: continue
            y = idx == e; xx = x[a + idx]
        else:
            y = P.err[a:b]; xx = x[a:b]
            if y.all() or not y.any(): continue
        r = rankdata(xx); n1 = y.sum(); n0 = len(y) - n1
        v.append((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(v))
def fused_eval(P, s, k=None):
    z = L.answer_z(s, P.off); kk = L.gap_counts(z, P.off) if k is None else k
    f = L.topk_flags(z, P.off, kk); r = RA.score_flags(P, f)
    return {a: float(b) for a, b in r.items() if not a.startswith('_')}
