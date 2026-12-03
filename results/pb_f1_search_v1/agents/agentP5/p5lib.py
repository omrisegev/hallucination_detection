"""agentP5 library: head-2 (global step score) constructions + the frozen Rule-C tau procedure, LABEL-FREE.

Nothing in this file reads a gold label. `build()` strips every label attribute from the dev pool right after
load_dev (Cd.lab, err, y_ans, wrong_step, clean_step, keep, cls -> deleted) and drops the labelled metrics of
load_dev's step_eval (ev0 keeps only 'W'), so any accidental label access raises.

The matched-prefix pseudo-benchmark is built with agentS2/pseudo.py's own functions (prefix_pool, rez11, pipeline,
pseudo_metric, subset_of); the item loop below is a verbatim copy of the 8 lines of pseudo.main that assemble the
pairs (pseudo.main itself also writes files, so it is not called).
"""
import sys, json, numpy as np
from scipy.special import ndtri, logit
from scipy.stats import rankdata

WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1'); sys.path.insert(0, f'{WS}/agentS2')
from common import load_dev, RA, L, S, D, WDIR  # noqa: E402
import pseudo as PS  # noqa: E402

ALPHAS = PS.ALPHAS
LABEL_ATTRS = ('lab', 'err', 'y_ans', 'wrong_step', 'clean_step', 'keep', 'cls')
N16, DIG = L.N16, L.DIG


# ============================================================== data
def strip_labels(P):
    for k in LABEL_ATTRS:
        if hasattr(P, k): delattr(P, k)
    return P


def build(bench, draws=10, keep_labels=False):
    """Real dev pool + matched-prefix pseudo-benchmark (V3 and V4 pairs, k >= 1), all label-free."""
    B = load_dev(bench, draws=draws)
    Cd = B['Cd']
    if not keep_labels:
        strip_labels(Cd); B['ev0'] = {'W': B['ev0']['W']}
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    items_c, items_w, kk, fam = [], [], [], []
    for V in ('V3', 'V4'):                                   # verbatim from pseudo.main
        P = D.load_pool(WDIR, bench, V, split); P = P.subset(P.side == 'dev'); P, drop = RA.aligned(P, Cd)
        assert drop == 0
        pj = RA.parent_index(P, Cd)
        for j in range(P.n):
            k = int(P.k[j])
            if k < 1: continue
            items_c.append((Cd, pj[j], k)); items_w.append((P, j, k)); kk.append(k); fam.append(V)
    kk = np.array(kk); fam = np.array(fam)
    Pc = PS.prefix_pool(items_c, bench); Pw = PS.prefix_pool(items_w, bench)
    rc, rw = PS.pipeline(Pc, B), PS.pipeline(Pw, B)
    rawc = PS.rez11(D.readout(Pc), Pc.off); raww = PS.rez11(D.readout(Pw), Pw.off)
    npair = len(kk)
    off = np.r_[0, np.cumsum(np.r_[kk + 1, kk + 1])].astype(np.int64)
    sub = PS.subset_of(np.r_[Pc.uids, Pw.uids]); kerr = np.r_[np.full(npair, -1), kk]
    f = np.r_[rc['f'], rw['f']]
    sgP0 = np.r_[rc['sg'], rw['sg']]
    parent_group = np.array([Cd.group[i] for _, i, _ in items_c])
    return dict(bench=bench, B=B, Cd=Cd, raw=B['rawC'], s0=B['s0'], f0=B['f0'], sg0=B['sgC'], AM=B['AM'],
                Pc=Pc, Pw=Pw, rawc=rawc, raww=raww, kk=kk, fam=fam, npair=npair, off=off, sub=sub, kerr=kerr, f=f,
                sgP0=sgP0, parent_group=parent_group, n=np.diff(Cd.off))


# ============================================================== fast metrics (checked equal to PS.pseudo_metric)
def first_flag(flags, off):
    pos = np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off))
    BIG = 1 << 40
    loc = np.where(flags, pos, BIG)
    m = np.minimum.reduceat(loc, off[:-1])
    m[np.diff(off) == 0] = BIG
    return np.where(m >= BIG, -1, m)


def pb_f1(pred, kerr, sub, w=None):
    """PB-style average F1 over the 4 subsets; w = optional answer weights (bootstrap)."""
    w = np.ones(len(pred)) if w is None else w
    F = []
    for s in L.SUBSETS:
        e = (sub == s) & (kerr >= 0); k = (sub == s) & (kerr < 0)
        ea = 100 * np.sum(w[e] * (pred[e] == kerr[e])) / max(np.sum(w[e]), 1e-12)
        ca = 100 * np.sum(w[k] * (pred[k] == -1)) / max(np.sum(w[k]), 1e-12)
        F.append(2 * ea * ca / (ea + ca) if ea + ca > 0 else 0.)
    return float(np.mean(F))


def prm_counts(flags, off, kerr):
    err = np.zeros(off[-1], bool); w = kerr >= 0; err[off[:-1][w] + kerr[w]] = True
    return L.counts_by_answer(err, flags, np.ones(off[-1], bool), off)


def pmetric(bench, flags, off, kerr, sub, w=None):
    if bench == 'processbench':
        return pb_f1(first_flag(flags, off), kerr, sub, w)
    Cn = prm_counts(flags, off, kerr)
    if w is not None: Cn = Cn * w[:, None]
    return float(L.official_from_counts(Cn.sum(0)))


def tau_of(refv, be):
    return -np.inf if be >= 1 else (np.max(refv) if be <= 0 else np.quantile(refv, 1 - be))


def choose_tau(bench, sgP, f, off, kerr, sub, npair, w=None, rows_clean=None):
    """Frozen Rule-C procedure: tau = (1 - beta) quantile of sg over GAP-flagged pseudo-clean steps; beta on the
    .01 grid maximizes the pseudo-metric; ties -> the largest beta."""
    cl = np.arange(off[npair]) if rows_clean is None else rows_clean
    refv = sgP[cl][f[cl]]
    curve = np.array([pmetric(bench, f & (sgP > tau_of(refv, be)), off, kerr, sub, w) for be in ALPHAS])
    best = float(ALPHAS[np.flatnonzero(curve >= curve.max() - 1e-12)].max())
    return best, float(tau_of(refv, best)), curve


# ============================================================== transforms
class RGc:
    """Conditional RankGauss: per stratum and channel, mid-rank in the reference -> N(0,1). One stratum = L.RankGauss
    exactly (same masks: digit channels over active steps, 0 elsewhere; reference = finite values)."""

    def __init__(self, raw, act, strat=None, nS=1):
        strat = np.zeros(len(raw), int) if strat is None else strat
        self.nS = nS; self.ref = {}
        for s in range(nS):
            ms = strat == s
            for j, nm in enumerate(N16):
                m = ms & (act[:, DIG.index(nm)] if nm in DIG else True) & np.isfinite(raw[:, j])
                self.ref[s, j] = np.sort(raw[m, j])

    def __call__(self, raw, act, strat=None):
        strat = np.zeros(len(raw), int) if strat is None else strat
        out = np.zeros(raw.shape)
        for s in range(self.nS):
            ms = strat == s
            for j, nm in enumerate(N16):
                m = ms & (act[:, DIG.index(nm)] if nm in DIG else True)
                r = self.ref[s, j]; x = raw[m, j]
                if len(r) == 0: continue
                mid = (np.searchsorted(r, x, 'left') + np.searchsorted(r, x, 'right')) / 2.
                out[m, j] = ndtri(np.clip(mid / len(r), .5 / len(r), 1 - .5 / len(r)))
        return out


class RG1:
    """Plain RankGauss of arbitrary columns (no masks), fitted on reference columns."""

    def __init__(self, X):
        self.ref = [np.sort(X[np.isfinite(X[:, j]), j]) for j in range(X.shape[1])]

    def __call__(self, X):
        out = np.zeros(X.shape)
        for j, r in enumerate(self.ref):
            x = X[:, j]; mid = (np.searchsorted(r, x, 'left') + np.searchsorted(r, x, 'right')) / 2.
            out[:, j] = ndtri(np.clip(mid / len(r), .5 / len(r), 1 - .5 / len(r)))
        return out


def pos_bins(pos, edges):
    return np.searchsorted(edges, pos, side='right')


def jump_mean(G, off):
    """J_t = G_t - mean(G_0..t-1) within the answer (causal); J_0 = 0."""
    J = np.zeros(G.shape)
    for a, b in zip(off[:-1], off[1:]):
        if b - a < 2: continue
        cs = np.cumsum(G[a:b], 0)
        prev_mean = cs[:-1] / np.arange(1, b - a)[:, None]
        J[a + 1:b] = G[a + 1:b] - prev_mean
    return J


def jump_prev(G, off):
    """D_t = G_t - G_t-1 within the answer; D_0 = 0."""
    J = np.zeros(G.shape)
    for a, b in zip(off[:-1], off[1:]):
        if b - a < 2: continue
        J[a + 1:b] = G[a + 1:b] - G[a:b - 1]
    return J


def jump_record(G, off):
    """R_t = G_t - max(G_0..t-1) within the answer; R_0 = 0."""
    J = np.zeros(G.shape)
    for a, b in zip(off[:-1], off[1:]):
        if b - a < 2: continue
        J[a + 1:b] = G[a + 1:b] - np.maximum.accumulate(G[a:b - 1], 0)
    return J


def run_max(x, off):
    out = np.empty_like(x)
    for a, b in zip(off[:-1], off[1:]):
        out[a:b] = np.maximum.accumulate(x[a:b])
    return out


# ============================================================== weights
def rank_one_offdiag(Sm, anchor=0, iters=500):
    """Re-implementation (agentP5) of the Parisi off-diagonal rank-one fit: S_ij ~= u_i u_j (i != j), iterated
    diagonal replacement; sign fixed by u[anchor] > 0."""
    Sm = np.asarray(Sm, float); off = ~np.eye(len(Sm), dtype=bool)
    M = np.where(off, Sm, 0.); w, V = np.linalg.eigh(M); u = V[:, -1] * np.sqrt(max(w[-1], 0.))
    for _ in range(iters):
        M = np.where(off, Sm, np.outer(u, u)); w, V = np.linalg.eigh(M)
        un = V[:, -1] * np.sqrt(max(w[-1], 0.))
        if un @ u < 0: un = -un
        if np.max(np.abs(un - u)) < 1e-12: u = un; break
        u = un
    if u[anchor] < 0: u = -u
    return u


def spectral_binary(V, anchor=0):
    """Re-implementation (agentP5) of the Jaffe-2015 moment estimator for +-1 votes (+1 = error):
    Cov(v_i, v_j) = (1 - b^2) d_i d_j; E[c_i c_j c_k] = -2 b (1 - b^2) d_i d_j d_k; E[v_i] = psi_i - eta_i + d_i b."""
    V = np.asarray(V, float); mu = V.mean(0); Xc = V - mu; n = len(V); m = V.shape[1]
    Sm = Xc.T @ Xc / n
    u = rank_one_offdiag(Sm, anchor)
    I, J, K = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing='ij'); sel = (I < J) & (J < K)
    i, j, k = I[sel], J[sel], K[sel]
    t = (Xc[:, i] * Xc[:, j] * Xc[:, k]).mean(0)
    P = u[i] * u[j] * u[k]
    s = float(t @ P / (P @ P)) if P @ P > 0 else 0.
    b = -s / np.sqrt(s * s + 4)
    delta = u / np.sqrt(1 - b * b)
    psi = np.clip((1 + delta + mu - delta * b) / 2, 0, 1)
    eta = np.clip((1 + delta - mu + delta * b) / 2, 0, 1)
    return dict(u=u, b=float(b), prevalence=float((1 + b) / 2), delta=delta, psi=psi, eta=eta)


def lw_of(psi, eta):
    return .5 * (logit(np.clip(psi, .001, .999)) + logit(np.clip(eta, .001, .999)))


class LinHead:
    """sg = sign * (X @ W): L-SML linear map fitted on the real pool (lsml_linear), oriented by corr with s0."""

    def __init__(self, Xr, s0, anchor=None):
        self.s_fit, self.W, self.meta = L.lsml_linear(Xr, anchor)
        self.sign = 1. if np.corrcoef(Xr @ self.W, s0)[0, 1] >= 0 else -1.

    def __call__(self, X):
        return self.sign * (X @ self.W)


class C4UHead:
    """C4.U-style head on columns X (agentP5 re-implementation of the recipe's steps 3-7, without a PRM):
    groups = the L-SML partition of X (lsml_linear on the real pool); C4 orientation of every column by the sign of
    corr(x_j, s) with s the L-SML score; standardization over the real pool; within groups >= 3: Parisi |u| weights
    (off-diagonal rank-one fit), pairs/singletons equal; group score standardized; group vote +1 iff sum w_i v_i > 0
    with member votes `vote` ('median': oriented column above its pool median; 'gap': GAP flags of the oriented
    column within the answer); Jaffe-2015 spectral fit on the group votes, anchored on the group most correlated with
    s; sg = sum_k lw_k * group score_k, lw = (logit psi + logit eta) / 2. Final orientation by corr with s0."""

    def __init__(self, Xr, off, s0, vote='median', cross='jaffe', within='parisi', groups=None, std_groups=True, regroup=False):
        self.std_groups = std_groups
        s, W, meta = L.lsml_linear(Xr)
        self.meta = meta; g = meta['groups'] if groups is None else groups
        self.sgn = np.array([1. if np.corrcoef(Xr[:, j], s)[0, 1] >= 0 else -1. for j in range(Xr.shape[1])])
        Xo = Xr * self.sgn; self.mu, self.sd = Xo.mean(0), Xo.std(0); self.sd[self.sd == 0] = 1
        Z = (Xo - self.mu) / self.sd
        if regroup:
            _, _, m2 = L.lsml_linear(Z); g = m2['groups']; self.meta = m2
        if vote == 'median':
            self.med = np.median(Z, 0); Vm = np.where(Z > self.med, 1., -1.)
        else:
            Vm = np.column_stack([np.where(L.gap_flags(Z[:, j], off), 1., -1.) for j in range(Z.shape[1])])
        self.groups, self.wts, self.gm, self.gs = [], [], [], []
        VG, XG = [], []
        for idx in g:
            idx = np.asarray(idx, int); wt = np.ones(len(idx))
            if within == 'parisi' and len(idx) >= 3: wt = np.abs(rank_one_offdiag(np.cov(Z[:, idx].T)))
            elif within == 'lsml':
                wt = np.abs(W[idx]) * self.sd[idx]          # L-SML's own within weights on standardized columns
            wt = wt / wt.sum()
            zs = Z[:, idx] @ wt; self.gm.append(zs.mean()); self.gs.append(zs.std() if self.std_groups else 1.)
            XG.append((zs - zs.mean()) / self.gs[-1]); VG.append(np.where(Vm[:, idx] @ wt > 0, 1., -1.))
            self.groups.append(idx); self.wts.append(wt)
        XG, VG = np.column_stack(XG), np.column_stack(VG)
        self.anchor = int(np.argmax([np.corrcoef(XG[:, k], s)[0, 1] for k in range(XG.shape[1])]))
        self.K = XG.shape[1]
        if cross == 'jaffe' and self.K >= 3:
            sp = spectral_binary(VG, self.anchor); self.sp = sp; self.lw = lw_of(sp['psi'], sp['eta'])
        elif cross == 'rank1' and self.K >= 3:
            self.sp = None; self.lw = np.abs(rank_one_offdiag(np.cov(XG.T), self.anchor))
        elif cross == 'sml' and self.K >= 2:
            Ro = np.cov(XG.T); np.fill_diagonal(Ro, 0.); _, vec = np.linalg.eigh(Ro); v = vec[:, -1]
            if np.sum(v > 0) < self.K / 2: v = -v
            self.sp = None; self.lw = v
        elif cross == 'equal' or self.K < 3:
            self.sp = None; self.lw = np.ones(self.K)
        else:
            raise ValueError(cross)
        sgr = XG @ self.lw
        self.sign = 1. if np.corrcoef(sgr, s0)[0, 1] >= 0 else -1.

    def __call__(self, X):
        Z = (X * self.sgn - self.mu) / self.sd
        XG = np.column_stack([(Z[:, idx] @ wt - m) / sdv for idx, wt, m, sdv in zip(self.groups, self.wts, self.gm, self.gs)])
        return self.sign * (XG @ self.lw)

    def info(self):
        d = dict(K=self.K, groups=[list(map(int, g)) for g in self.groups], weights=[np.round(w, 4).tolist() for w in self.wts],
                 lw=np.round(self.lw, 4).tolist(), anchor=self.anchor)
        if self.sp is not None:
            d.update(psi=np.round(self.sp['psi'], 4).tolist(), eta=np.round(self.sp['eta'], 4).tolist(), prevalence=round(self.sp['prevalence'], 4))
        return d


# ============================================================== label-free evaluation of one head-2 score
def labelfree_eval(ctx, sg_real, sgc, sgw, nboot=0, ref=None, seed=7):
    """sg_real on the real dev steps, sgc / sgw on the parent / child prefixes (all oriented: higher = riskier).
    Returns the Rule-C tau procedure outputs + synthetic-pair separation at k."""
    bench, off, kerr, sub, npair, f, kk = ctx['bench'], ctx['off'], ctx['kerr'], ctx['sub'], ctx['npair'], ctx['f'], ctx['kk']
    sgP = np.r_[sgc, sgw]
    beta, tau, curve = choose_tau(bench, sgP, f, off, kerr, sub, npair)
    Cd = ctx['Cd']; f0 = ctx['f0']
    fl = f0 & (sg_real > tau)
    nfl = np.add.reduceat(fl.astype(int), Cd.off[:-1])
    offc = ctx['Pc'].off; offw = ctx['Pw'].off
    a = sgc[offc[:-1] + kk]; b = sgw[offw[:-1] + kk]
    pair = (b > a) + .5 * (b == a)
    clean_ref = sgP[:off[npair]][f[:off[npair]]]
    out = dict(beta=beta, tau=tau, pseudo_max=float(curve.max()), pseudo_at_ruleC_beta=None,
               real_zero_flag_share=float(np.mean(nfl == 0)), real_keep_share=float(fl.sum() / f0.sum()),
               paired_sep_k=float(pair.mean()), paired_sep_k_V3=float(pair[ctx['fam'] == 'V3'].mean()),
               paired_sep_k_V4=float(pair[ctx['fam'] == 'V4'].mean()),
               d_std=float(np.mean(b - a) / sg_real.std()),
               auc_childk_vs_flagged_clean=L.auroc(np.r_[np.ones(len(b)), np.zeros(len(clean_ref))].astype(bool), np.r_[b, clean_ref]),
               auc_childk_vs_parentk=L.auroc(np.r_[np.ones(len(b)), np.zeros(len(a))].astype(bool), np.r_[b, a]),
               corr_with_sg0=float(np.corrcoef(sg_real, ctx['sg0'])[0, 1]), corr_with_s0=float(np.corrcoef(sg_real, ctx['s0'])[0, 1]),
               curve=curve)
    if nboot:
        out['boot'] = boot_vs_ref(ctx, sgP, ref, nboot, seed)
    return out, fl


def boot_vs_ref(ctx, sgP, sgP_ref, nboot, seed=7):
    """LABEL-FREE group bootstrap (parent question groups) of the pseudo-metric with beta RE-CHOSEN in each draw,
    design minus reference. Answer weights = draw counts of the parent group."""
    bench, off, kerr, sub, npair, f = ctx['bench'], ctx['off'], ctx['kerr'], ctx['sub'], ctx['npair'], ctx['f']
    ug, gi = np.unique(ctx['parent_group'], return_inverse=True); rng = np.random.default_rng(seed)
    gi2 = np.r_[gi, gi]
    d, bm, br = [], [], []
    rows_step_pair = np.repeat(np.arange(2 * npair), np.diff(off))
    for _ in range(nboot):
        cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(float)
        w = cnt[gi2]
        vals = []
        for sg in (sgP, sgP_ref):
            # weighted quantile reference: replicate GAP-flagged pseudo-clean steps by their weight
            cl = np.arange(off[npair]); m = f[cl]; ws = w[rows_step_pair[cl]][m]; v = sg[cl][m]
            o = np.argsort(v); v, ws = v[o], ws[o]; cw = np.cumsum(ws)
            curve = []
            for be in ALPHAS:
                if be >= 1: t = -np.inf
                elif be <= 0: t = v[ws > 0].max()
                else:
                    q = 1 - be; tot = cw[-1]
                    # quantile on the replicated sample, np.quantile 'linear' approximated by the weighted CDF
                    t = v[min(np.searchsorted(cw, q * tot, 'left'), len(v) - 1)]
                curve.append(pmetric(bench, f & (sg > t), off, kerr, sub, w))
            curve = np.array(curve); vals.append(curve.max())
        bm.append(vals[0]); br.append(vals[1]); d.append(vals[0] - vals[1])
    d = np.array(d)
    return dict(diff_mean=float(d.mean()), diff_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                p_le0=float(np.mean(d <= 0)))


# ============================================================== fast curves (interval form; checked equal to choose_tau)
def pb_intervals(sgP, f, off, kerr):
    """Per pseudo answer, the tau interval [lo, hi) on which the PB-style prediction is right.
    clean: no GAP flag survives  <=> tau >= max flagged sg  -> [M_all, +inf)
    wrong: first surviving flag == k <=> k flagged, tau < sg_k, tau >= max flagged sg before k -> [M_<k, sg_k)."""
    n = len(off) - 1; lo = np.full(n, np.inf); hi = np.full(n, -np.inf)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        fl = f[a:b]; s = sg = sgP[a:b]
        if kerr[j] < 0:
            lo[j] = s[fl].max() if fl.any() else -np.inf; hi[j] = np.inf
        else:
            k = kerr[j]
            if not fl[k]: continue
            e = fl[:k]; lo[j] = s[:k][e].max() if e.any() else -np.inf; hi[j] = s[k]
    return lo, hi


def pb_curve_fast(taus, lo, hi, kerr, sub, w=None):
    w = np.ones(len(lo)) if w is None else w
    ok = (taus[:, None] >= lo[None]) & (taus[:, None] < hi[None])          # (T, n)
    F = np.zeros(len(taus))
    for s in L.SUBSETS:
        e = (sub == s) & (kerr >= 0); k = (sub == s) & (kerr < 0)
        ea = 100 * (ok[:, e] @ w[e]) / max(w[e].sum(), 1e-12); ca = 100 * (ok[:, k] @ w[k]) / max(w[k].sum(), 1e-12)
        F += np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-12), 0.) / 4
    return F


def prm_curve_fast(taus, sgP, f, off, kerr, w=None):
    n = len(off) - 1; w = np.ones(n) if w is None else w
    err = np.zeros(off[-1], bool); ww = kerr >= 0; err[off[:-1][ww] + kerr[ww]] = True
    ws = np.repeat(w, np.diff(off))
    idx = np.flatnonzero(f); v = sgP[idx]; e = err[idx]; wv = ws[idx]
    tot_valid = ws[~err].sum(); tot_err = ws[err].sum()
    out = []
    for t in taus:
        fl = v > t
        fn = wv[fl & ~e].sum()          # valid step flagged (pred error)
        tn = wv[fl & e].sum()           # error step flagged
        tp = tot_valid - fn; fp = tot_err - tn
        out.append(float(L.official_from_counts(np.array([tp, fp, tn, fn]))))
    return np.array(out)


def taus_of(refv, w_ref=None):
    """tau for every beta of the grid: np.quantile 'linear' (unweighted) or a weighted CDF (bootstrap)."""
    if w_ref is None:
        return np.array([tau_of(refv, be) for be in ALPHAS])
    o = np.argsort(refv); v, ws = refv[o], w_ref[o]; keep = ws > 0; v, ws = v[keep], ws[keep]; cw = np.cumsum(ws); tot = cw[-1]
    t = []
    for be in ALPHAS:
        if be >= 1: t.append(-np.inf)
        elif be <= 0: t.append(v.max())
        else: t.append(v[min(np.searchsorted(cw, (1 - be) * tot, 'left'), len(v) - 1)])
    return np.array(t)


class FastPseudo:
    def __init__(self, ctx, sgP):
        self.ctx = ctx; self.sgP = sgP; c = ctx
        self.rows_cl = np.arange(c['off'][c['npair']])
        self.mcl = c['f'][self.rows_cl]
        self.refv = sgP[self.rows_cl][self.mcl]
        self.step_ans = np.repeat(np.arange(2 * c['npair']), np.diff(c['off']))
        if c['bench'] == 'processbench':
            self.lo, self.hi = pb_intervals(sgP, c['f'], c['off'], c['kerr'])

    def curve(self, w=None):
        c = self.ctx
        if w is None: taus = taus_of(self.refv)
        else: taus = taus_of(self.refv, w[self.step_ans[self.rows_cl]][self.mcl])
        if c['bench'] == 'processbench':
            return pb_curve_fast(taus, self.lo, self.hi, c['kerr'], c['sub'], w), taus
        return prm_curve_fast(taus, self.sgP, c['f'], c['off'], c['kerr'], w), taus

    def choose(self, w=None):
        cv, taus = self.curve(w)
        i = int(np.flatnonzero(cv >= cv.max() - 1e-12).max())
        return float(ALPHAS[i]), float(taus[i]), float(cv.max()), cv


def boot_fast(ctx, sgP_list, nboot=200, seed=7):
    """LABEL-FREE group bootstrap (parent question groups; a pair = 2 pseudo answers sharing one weight) of the
    pseudo-metric maximum with beta RE-CHOSEN per draw, for several head-2 scores at once (same draws)."""
    ug, gi = np.unique(ctx['parent_group'], return_inverse=True); gi2 = np.r_[gi, gi]
    rng = np.random.default_rng(seed); FP = [FastPseudo(ctx, s) for s in sgP_list]
    M = np.zeros((nboot, len(FP))); Bt = np.zeros((nboot, len(FP)))
    for d in range(nboot):
        cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(float); w = cnt[gi2]
        for q, fp in enumerate(FP):
            be, _, mx, _ = fp.choose(w); M[d, q] = mx; Bt[d, q] = be
    return M, Bt


def jump_mean_prior(G, off, center=0.):
    """J_t = G_t - mean(G_0..t-1) for t >= 1; J_0 = G_0 - center (empty history -> the pool centre of the
    RankGauss channels, 0)."""
    J = jump_mean(G, off)
    J[off[:-1][np.diff(off) > 0]] = G[off[:-1][np.diff(off) > 0]] - center
    return J


def jump_mean_shrunk(G, off):
    """J_t = G_t - (sum_{s<t} G_s) / (t + 1): running mean with one prior pseudo-step at the pool centre 0."""
    J = np.zeros(G.shape)
    for a, b in zip(off[:-1], off[1:]):
        if b == a: continue
        cs = np.r_[np.zeros((1, G.shape[1])), np.cumsum(G[a:b - 1], 0)]
        J[a:b] = G[a:b] - cs / np.arange(1, b - a + 1)[:, None]
    return J


class ImputeJ0:
    """Missing-view imputation for step 0: J_0 := E[J | G] from a least-squares fit of each jump column on the 16
    level columns over the steps t >= 1 of the real pool (label-free)."""

    def __init__(self, G, J, off):
        t0 = np.zeros(len(G), bool); t0[off[:-1][np.diff(off) > 0]] = True
        A = np.column_stack([np.ones((~t0).sum()), G[~t0]])
        self.B, *_ = np.linalg.lstsq(A, J[~t0], rcond=None)

    def __call__(self, G, J, off):
        J = J.copy(); i0 = off[:-1][np.diff(off) > 0]
        J[i0] = np.column_stack([np.ones(len(i0)), G[i0]]) @ self.B
        return J
