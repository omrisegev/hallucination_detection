"""LABEL-FREE (agentP4). Pseudo-benchmark designs for Rule C's single threshold tau (gate: GAP flag kept iff sg > tau).
Reads only the label-free caches written by build.py. A design = (prefix design, pair mask, pair weights, metric).
tau grid = Rule C's: (1 - beta) quantile of sg over the GAP-flagged pseudo-clean steps of the INCLUDED pairs, beta in
0, .01, ..., 1 (beta 1 -> -inf, beta 0 -> max); the beta with the max pseudo-metric is chosen, ties -> the largest beta."""
import numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
CACHE = f'{WS}/agentP4/cache'
BETAS = np.round(np.arange(0, 1.0001, .01), 2)
SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')
_Z = {}


def load(bench):
    if bench not in _Z:
        F = np.load(f'{CACHE}/PAIRS_{bench}.npz', allow_pickle=False)
        _Z[bench] = {k: F[k] for k in F.files}
    return _Z[bench]


def offs(lens):
    return np.r_[0, np.cumsum(lens)].astype(np.int64)


def answer_stats(Z, dn, side):
    """Per pseudo answer: M = max sg over GAP flags; for the wrong side also fk, sgk, pre (max flagged sg before k)."""
    e = Z[f'{dn}_e']; o = offs(e + 1); f = Z[f'{dn}_{side}_f']; sg = Z[f'{dn}_{side}_sg']; k = Z['k']
    v = np.where(f, sg, -np.inf)
    M = np.maximum.reduceat(v, o[:-1])
    out = dict(M=M, off=o)
    if side == 'w':
        idx = o[:-1] + k
        out['fk'] = f[idx]; out['sgk'] = sg[idx]
        pre = np.full(len(k), -np.inf)
        for i, (a, kk) in enumerate(zip(o[:-1], k)):
            if kk > 0:
                pre[i] = v[a:a + kk].max()
        out['pre'] = pre
    return out


def ref_values(Z, dn, mask, mult=None):
    e = Z[f'{dn}_e']; f = Z[f'{dn}_c_f']; sg = Z[f'{dn}_c_sg']
    rows = np.repeat(mask, e + 1)
    if mult is None:
        return sg[rows & f]
    m = np.repeat(np.asarray(mult, int), e + 1)
    return np.repeat(sg[rows & f], m[rows & f])


def tau_of(ref, beta):
    return -np.inf if beta >= 1 else (np.max(ref) if beta <= 0 else np.quantile(ref, 1 - beta))


def pb_curve(Z, dn, mask, w, T, statc=None, statw=None):
    """PB-style pseudo F1 per tau in T: per subset HM(weighted exact hit at k on pseudo-wrong, weighted 0-kept-flag
    share on pseudo-clean), mean over the subsets present. Also returns macro err-acc and clean-acc."""
    sc = statc or answer_stats(Z, dn, 'c'); sw = statw or answer_stats(Z, dn, 'w')
    T = np.asarray(T, float)[None, :]
    ok_c = (sc['M'][:, None] <= T)
    hit = sw['fk'][:, None] & (sw['pre'][:, None] <= T) & (T < sw['sgk'][:, None])
    sub = Z['sub']; F1, EA, CA = [], [], []
    for s in SUBSETS:
        m = mask & (sub == s)
        if not m.any(): continue
        ww = w[m]
        ea = 100 * (ww @ hit[m]) / ww.sum(); ca = 100 * (ww @ ok_c[m]) / ww.sum()
        F1.append(np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-12), 0.)); EA.append(ea); CA.append(ca)
    return np.mean(F1, 0), np.mean(EA, 0), np.mean(CA, 0)


def _sum_above(vals, wts, T):
    o = np.argsort(vals); v = vals[o]; c = np.r_[0, np.cumsum(wts[o])]
    return c[-1] - c[np.searchsorted(v, T, 'right')]


def prm_curve(Z, dn, mask, w, T, include_clean=True):
    """PRMScore-style pseudo metric per tau: steps of pseudo-wrong answers 0..e (error at k, others valid) and, if
    include_clean, all steps of pseudo-clean answers (valid). Kept flag = GAP flag & sg > tau. Weighted counts."""
    e = Z[f'{dn}_e']; k = Z['k']; T = np.asarray(T, float)
    lens = e + 1
    rw = np.repeat(mask, lens); ww = np.repeat(w, lens)
    o = offs(lens); err = np.zeros(o[-1], bool); err[o[:-1] + k] = True
    fw, sgw = Z[f'{dn}_w_f'], Z[f'{dn}_w_sg']
    V_tot = (ww * (rw & ~err)).sum(); E_tot = (ww * (rw & err)).sum()
    fn = _sum_above(sgw[rw & ~err & fw], ww[rw & ~err & fw], T)
    tn = _sum_above(sgw[rw & err & fw], ww[rw & err & fw], T)
    if include_clean:
        fc, sgc = Z[f'{dn}_c_f'], Z[f'{dn}_c_sg']
        V_tot = V_tot + (ww * rw).sum()
        fn = fn + _sum_above(sgc[rw & fc], ww[rw & fc], T)
    tp = V_tot - fn; fp = E_tot - tn
    f1p = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12); f1n = 2 * tn / np.maximum(2 * tn + fp + fn, 1e-12)
    return 50 * (f1p + f1n)


def choose(bench, Z, dn='k', mask=None, w=None, metric='official', betas=BETAS, mult=None):
    """Rule C's selection on a design. metric: 'official' = Rule C's per-benchmark pseudo-metric (PB style for PB,
    PRMScore with pseudo-clean steps for PRMBench); 'prm_wrong_only' = PRMScore on pseudo-wrong answers only."""
    npair = len(Z['k']); mask = np.ones(npair, bool) if mask is None else mask
    w = np.ones(npair) if w is None else np.asarray(w, float)
    if mult is not None:
        w = w * mult; mask = mask & (np.asarray(mult) > 0)
    ref = ref_values(Z, dn, mask, mult)
    T = np.array([tau_of(ref, b) for b in betas])
    if bench == 'processbench' and metric == 'official':
        cv, ea, ca = pb_curve(Z, dn, mask, w, T)
    elif metric == 'official':
        cv = prm_curve(Z, dn, mask, w, T, include_clean=True); ea = ca = None
    elif metric == 'prm_wrong_only':
        cv = prm_curve(Z, dn, mask, w, T, include_clean=False); ea = ca = None
    else:
        raise ValueError(metric)
    i = int(np.flatnonzero(cv >= cv.max() - 1e-12).max())
    return dict(beta=float(betas[i]), tau=float(T[i]), pseudo_max=float(cv[i]), curve=cv, T=T, ea=ea, ca=ca,
                n_pairs=int(mask.sum()), ess=float(w[mask].sum() ** 2 / (w[mask] ** 2).sum()))


def real_stats(Z, tau):
    """Label-free stats of the real dev application f0 & (sgC > tau)."""
    f0, sg, o = Z['real_f0'], Z['real_sg'], Z['real_off']
    fl = f0 & (sg > tau)
    zero = np.add.reduceat(fl.astype(int), o[:-1]) == 0
    return dict(zero_flag_share=float(zero.mean()), keep_share=float(fl.sum() / f0.sum()))
