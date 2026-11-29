from common import *
from scipy.stats import spearmanr
cache = pickle.load(open(OUT / 'cache.pkl', 'rb'))
SEL = json.load(open(EXP / 'SELECTION.json')); SGN = np.r_[SEL['sign'], np.ones(5)]
N16 = L.N16

def within_auc(x, P):
    """PRMB: wrong vs non-wrong steps inside each answer having both; PB: first error vs earlier steps. Mean over answers."""
    v = []
    for j, (a, b) in enumerate(zip(P.off[:-1], P.off[1:])):
        if P.bench == 'processbench':
            if P.lab[j] <= 0: continue
            y = np.zeros(P.lab[j] + 1, bool); y[-1] = True; xx = x[a:a + P.lab[j] + 1]
        else:
            y = P.err[a:b]; xx = x[a:b]
            if y.all() or not y.any(): continue
        r = rankdata(xx); n1 = y.sum(); n0 = len(y) - n1
        v.append((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(v))

def fused_metrics(P, s, f=None, k=None):
    if f is None:
        z = L.answer_z(s, P.off); kk = L.gap_counts(z, P.off) if k is None else k
        f = L.topk_flags(z, P.off, kk)
    r = RA.score_flags(P, f); r = {a: float(b) for a, b in r.items() if not a.startswith('_')}
    r['mean_k'] = float(np.add.reduceat(f.astype(int), P.off[:-1]).mean())
    return r, f

res = {}
for bench, side, P, edges in pools():
    key = f'{bench}/{side}'; R = res[key] = {}
    fw = CB.first_wrong(P); sm = CB.strata(P, fw, edges)
    ans = np.repeat(np.arange(P.n), np.diff(P.off))
    zpos = L.answer_z(P.pos.astype(float), P.off); zlen = L.answer_z(np.log(np.maximum(P.ntok, 1)).astype(float), P.off)
    top = cache[bench, side, 'top10']
    kt = L.gap_counts(L.answer_z(top['s'], P.off), P.off)
    for arm in ARMS:
        c = cache[bench, side, arm]; X, s, Wt, raw = c['X'], c['s'], c['W'], c['raw']
        sd = X.std(0); We = Wt * sd; Wn = We / np.abs(We).sum()
        grp = np.full(16, -1)
        for g, idx in enumerate(c['meta']['groups']): grp[idx] = g
        ch = {}
        for j in range(16):
            ch[N16[j]] = dict(
                w=float(Wn[j]), group=int(grp[j]),
                auc_raw_strat=float(CB.sauc(raw[:, j], *sm)), auc_r0_strat=float(CB.sauc(X[:, j], *sm)),
                auc_r0_within=within_auc(X[:, j], P),
                corr_zpos=float(np.corrcoef(X[:, j], zpos)[0, 1]), corr_zlen=float(np.corrcoef(X[:, j], zlen)[0, 1]))
        # within-group eigenvectors and cross weights
        gw = [(list(map(lambda i: N16[i], idx)), np.round(w, 3).tolist()) for idx, w in c['gw']]
        # correlations
        Cp = np.corrcoef(X.T); iu = np.triu_indices(16, 1); it = np.triu_indices(11, 1)
        cl = P.clean_step
        Cc = L.spearman_matrix(X[cl])
        corr = dict(mean_abs_all=float(np.abs(Cp[iu]).mean()), mean_abs_tok=float(np.abs(Cp[:11, :11][it]).mean()),
                    mean_abs_tok_step5=float(np.abs(Cp[:11, 11:]).mean()),
                    cond_clean_mean_abs=float(np.abs(Cc[iu]).mean()), cond_clean_tok=float(np.abs(Cc[:11, :11][it]).mean()),
                    mean_abs_corr_zpos=float(np.mean([abs(ch[n]['corr_zpos']) for n in N16[:11]])),
                    mean_abs_corr_zlen=float(np.mean([abs(ch[n]['corr_zlen']) for n in N16[:11]])))
        if arm == 'top10': Ctop, Cctop = Cp, Cc
        dC = Cc - Cctop; pairs = sorted([(float(dC[i, j]), N16[i], N16[j], float(Cctop[i, j]), float(Cc[i, j])) for i, j in zip(*iu)], key=lambda t: -abs(t[0]))[:8]
        corr['top_changed_clean_pairs'] = pairs
        # fused
        fm, f = fused_metrics(P, s, f=c['f'])
        fused = dict(within=within_auc(s, P), strat=float(CB.sauc(s, *sm)), **fm)
        # decomposition: new ranking with top10 counts; top10 ranking with new counts
        kn = L.gap_counts(L.answer_z(s, P.off), P.off)
        fused['new_rank_top10_k'] = fused_metrics(P, s, k=kt)[0]
        fused['top10_rank_new_k'] = fused_metrics(P, top['s'], k=kn)[0]
        fused['k_same_share'] = float((kn == kt).mean()); fused['k_mean_diff'] = float((kn - kt).mean())
        # oracles
        orc = {}
        sgnW = np.sign(Wt); sgnW[sgnW == 0] = 1
        e_lsml = X @ sgnW / 16                      # equal weights, signs from this arm's own L-SML
        e_top = X @ np.sign(top['W']) / 16          # equal weights, signs from top10 L-SML
        e_lab = X @ np.r_[[np.sign(ch[n]['auc_r0_strat'] - .5) for n in N16]] / 16   # equal, label signs (oracle)
        for nm, sc in (('equal_own_signs', e_lsml), ('equal_top10_signs', e_top), ('equal_label_signs', e_lab),
                       ('top10_W_on_this_X', X @ top['W']), ('this_W_on_top10_X', top['X'] @ Wt)):
            m, _ = fused_metrics(P, sc); orc[nm] = dict(within=within_auc(sc, P), strat=float(CB.sauc(sc, *sm)), **m)
        # L-SML with the top10 partition fixed
        gtop = np.full(16, 0)
        for g, idx in enumerate(top['meta']['groups']): gtop[idx] = g
        sg, _ = L.lsml(X, groups=gtop)
        m, _ = fused_metrics(P, sg); orc['lsml_top10_groups'] = dict(within=within_auc(sg, P), strat=float(CB.sauc(sg, *sm)), **m)
        R[arm] = dict(channels=ch, group_weights=gw, cross=np.round(c['cw'], 3).tolist(), K=c['meta']['K'],
                      corr=corr, fused=fused, oracle=orc, fused_sign_ok=bool(within_auc(s, P) > .5))
        print(key, arm, 'fused', {a: round(b, 4) for a, b in fused.items() if isinstance(b, float)}, flush=True)
        print('   oracle', {a: (round(b['within'], 4), round(b.get('PRMScore', b.get('SLA')), 2)) for a, b in orc.items()}, flush=True)
json.dump(res, open(OUT / 'ANALYSIS.json', 'w'), indent=1, default=float)
