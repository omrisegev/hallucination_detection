"""Estimators for C4U-rank+PRMnoise-count-v1 (PROTOCOL.md). Pure array functions: no data loading, no labels.

Notation (PROTOCOL.md section 2):
  V_i = 1[p_i > .5] the PRM vote; s_i the telemetry-only student score (out-of-fold); D_i = 1[s_i > t];
  psi = P(V=1|Y=1), eta = P(V=0|Y=0); b = P(Y=1) in the cell; g(s) = P(V=1|s) (isotonic, out-of-fold);
  pi_i = (g(s_i) - (1-eta)) / (psi+eta-1); q_i = P(Y_i=1 | s_i, V_i); k_a = round(sum_a q_i).
"""
import numpy as np
from scipy.stats import chi2
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, PoissonRegressor


class Failure(RuntimeError):
    """A pre-declared stop condition (not a crash)."""


# ------------------------------------------------------------------------------------------ bookkeeping
def answer_of_step(off):
    return np.repeat(np.arange(len(off) - 1), np.diff(off))


def strata_position(off, n_strata=3):
    """Stratum of each step from its relative position (i + .5) / n_a: equal-width bins on [0, 1]."""
    n = np.diff(off); a = answer_of_step(off)
    rel = (np.arange(off[-1]) - off[a] + .5) / n[a]
    return np.minimum((rel * n_strata).astype(int), n_strata - 1)


def group_folds(groups, k=5, seed=0):
    """Fold id per answer; all answers of one question group share a fold (groups: one label per answer)."""
    u, inv = np.unique(groups, return_inverse=True)
    perm = np.random.default_rng(seed).permutation(len(u))
    fold_of_group = np.empty(len(u), int); fold_of_group[perm] = np.arange(len(u)) % k
    return fold_of_group[inv]


def standardize(X):
    sd = X.std(0); sd[sd == 0] = 1.
    return (X - X.mean(0)) / sd


# ------------------------------------------------------------------------------------------ student and g
def student_oof(X, p, ans_fold, off, lo=.05, hi=.95, C=1.0, min_class=30, train_ans=None):
    """s_i = sigma(w'x_i + c), fitted per fold on the OTHER folds' confident steps (p < lo or p > hi) with label
    V = 1[p > .5]; telemetry only (the PRM is never an input). train_ans (bool per answer) restricts the fitting
    answers (Stage D). Returns out-of-fold s for every step and per-fold confident counts."""
    a = answer_of_step(off); fs = ans_fold[a]; V = p > .5; conf = (p < lo) | (p > hi)
    ok_ans = np.ones(len(off) - 1, bool) if train_ans is None else train_ans
    s = np.full(len(p), np.nan); info = []
    for f in np.unique(ans_fold):
        tr = (fs != f) & conf & ok_ans[a]
        n1, n0 = int(V[tr].sum()), int((~V[tr]).sum())
        info.append(dict(fold=int(f), n_conf_err=n1, n_conf_ok=n0))
        if min(n1, n0) < min_class:
            raise Failure(f'confident subset too small in fold {f}: {n1} error votes / {n0} valid votes (< {min_class})')
        m = LogisticRegression(C=C, max_iter=2000).fit(X[tr], V[tr])
        s[fs == f] = m.predict_proba(X[fs == f])[:, 1]
    return s, info


def isotonic_oof(s, V, ans_fold, off, train_ans=None):
    """g(s) = P(V=1 | s), increasing, fitted per fold on the other folds' steps."""
    a = answer_of_step(off); fs = ans_fold[a]
    ok_ans = np.ones(len(off) - 1, bool) if train_ans is None else train_ans
    g = np.full(len(s), np.nan)
    for f in np.unique(ans_fold):
        tr = (fs != f) & ok_ans[a]
        m = IsotonicRegression(y_min=0., y_max=1., increasing=True, out_of_bounds='clip').fit(s[tr], V[tr].astype(float))
        g[fs == f] = m.predict(s[fs == f])
    return g


# ------------------------------------------------------------------------------------------ PRM noise rates
def rogan_gladen(r_V, psi, eta):
    return (r_V - (1 - eta)) / (psi + eta - 1)


def hui_walter(V, D, h, n_starts=20, iters=5000, tol=1e-12, seed=0, w=None, init=None):
    """Two binary tests (V, D), S strata h with different prevalence b_h and constant accuracies.
    Unknowns psi, eta (V), psi_T, eta_T (D), b_1..b_S; maximum likelihood by EM on the S x 4 count table.
    Label switching is fixed by requiring psi + eta > 1 (the PRM is better than chance).
    Fit statistics: G^2 with df = 3S - (4 + S); max |observed - expected| cell probability (per stratum).
    w: optional step weights (bootstrap); init: a previous fit used as the single start (bootstrap)."""
    V = np.asarray(V, bool); D = np.asarray(D, bool); S = int(h.max()) + 1
    N = np.zeros((S, 2, 2))
    np.add.at(N, (h, V.astype(int), D.astype(int)), 1. if w is None else w)
    nh = N.sum((1, 2)); v = np.array([0, 1])[:, None]; d = np.array([0, 1])[None, :]
    rng = np.random.default_rng(seed); best = None
    for st in range(1 if init is not None else n_starts):
        if init is not None:
            ps, et, pt, at, b = init['psi'], init['eta'], init['psi_T'], init['eta_T'], np.array(init['b_h'])
        elif st == 0:
            ps, et, pt, at, b = .7, .9, .7, .9, np.full(S, .2)
        else:
            ps, et, pt, at = rng.uniform(.55, .95, 4); b = rng.uniform(.05, .5, S)
        ll_old = -np.inf
        for it in range(iters):
            L1 = (ps ** v * (1 - ps) ** (1 - v)) * (pt ** d * (1 - pt) ** (1 - d))            # P(v,d | Y=1)
            L0 = ((1 - et) ** v * et ** (1 - v)) * ((1 - at) ** d * at ** (1 - d))            # P(v,d | Y=0)
            P1 = b[:, None, None] * L1; P0 = (1 - b)[:, None, None] * L0; Pt = P1 + P0
            ll = float((N * np.log(np.maximum(Pt, 1e-300))).sum())
            W = N * P1 / Pt                                                                 # expected Y=1 counts
            n1, n0 = W.sum(), (N - W).sum()
            b = W.sum((1, 2)) / nh
            ps = W[:, 1, :].sum() / n1; pt = W[:, :, 1].sum() / n1
            et = (N - W)[:, 0, :].sum() / n0; at = (N - W)[:, :, 0].sum() / n0
            ps, et, pt, at = [float(np.clip(x, 1e-6, 1 - 1e-6)) for x in (ps, et, pt, at)]
            b = np.clip(b, 1e-6, 1 - 1e-6)
            if abs(ll - ll_old) < tol * max(1., abs(ll)):
                break
            ll_old = ll
        if ps + et < 1:                                                                     # label switch
            ps, et, pt, at, b = 1 - et, 1 - ps, 1 - at, 1 - pt, 1 - b
        if best is None or ll > best['ll'] + 1e-9:
            best = dict(ll=ll, psi=ps, eta=et, psi_T=pt, eta_T=at, b_h=b.copy(), iters=it + 1)
    ps, et, pt, at, b = best['psi'], best['eta'], best['psi_T'], best['eta_T'], best['b_h']
    L1 = (ps ** v * (1 - ps) ** (1 - v)) * (pt ** d * (1 - pt) ** (1 - d))
    L0 = ((1 - et) ** v * et ** (1 - v)) * ((1 - at) ** d * at ** (1 - d))
    E = nh[:, None, None] * (b[:, None, None] * L1 + (1 - b)[:, None, None] * L0)
    nz = N > 0
    G2 = float(2 * (N[nz] * np.log(N[nz] / E[nz])).sum()); df = 3 * S - (4 + S)
    best.update(b=float((b * nh).sum() / nh.sum()), G2=G2, df=df, p_value=float(chi2.sf(G2, df)) if df > 0 else float('nan'),
                max_abs_resid=float(np.abs(N / nh[:, None, None] - E / nh[:, None, None]).max()),
                n_h=nh.tolist(), b_h=[float(x) for x in b], youden=ps + et - 1)
    return best


def conf_mixture(s, p, lo=.05, hi=.95, bins=None, iters=2000, tol=1e-10, use=None, w=None):
    """CONF estimator. f1, f0 = histograms of logit(s) on confident steps with V=1 / V=0; the cell's mixture weight b
    by EM with f0, f1 fixed (Saerens et al. 2002); psi, eta from the posterior weights w_i.
    `use` (bool per step) restricts the steps used (Stage D); w: optional step weights (bootstrap).
    bins (default) = clip(floor(smaller confident class / 20), 5, 40), so each class has ~20 steps per bin (REVIEW_1 #2).
    psi and eta are clipped to [0, 1] (REVIEW_1 #5)."""
    use = np.ones(len(s), bool) if use is None else use
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    z = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
    V = p > .5; conf = ((p < lo) | (p > hi)) & use
    if bins is None:
        bins = int(np.clip(min((conf & V).sum(), (conf & ~V).sum()) // 20, 5, 40))
    edges = np.quantile(z[use], np.linspace(0, 1, bins + 1)); edges[0] -= 1e-9; edges[-1] += 1e-9
    idx = np.clip(np.searchsorted(edges, z, side='right') - 1, 0, bins - 1)
    f1 = np.bincount(idx[conf & V], w[conf & V], minlength=bins) + .5; f0 = np.bincount(idx[conf & ~V], w[conf & ~V], minlength=bins) + .5
    f1, f0 = f1 / f1.sum(), f0 / f0.sum()
    cnt = np.bincount(idx[use], w[use], minlength=bins).astype(float)
    b = .2
    for it in range(iters):
        wb = b * f1 / (b * f1 + (1 - b) * f0)
        bn = float((cnt * wb).sum() / cnt.sum())
        if abs(bn - b) < tol:
            b = bn; break
        b = bn
    wy = (b * f1 / (b * f1 + (1 - b) * f0))[idx]                                          # ~ P(Y=1 | s)
    # Under CI, E[V | s] = (1 - eta) + (psi + eta - 1) * P(Y=1 | s): least squares of V on w gives intercept 1 - eta
    # and slope psi + eta - 1. (Weighting V by w directly is biased: E[w V] != P(Y=1, V=1) when V is informative.)
    slope, icpt = np.polyfit(wy[use], V[use].astype(float), 1, w=np.sqrt(w[use]))
    eta, psi = float(np.clip(1 - icpt, 0, 1)), float(np.clip(icpt + slope, 0, 1))
    return dict(b=b, psi=psi, eta=eta, youden=psi + eta - 1, iters=it + 1, bins=bins, n_conf_err=int((conf & V).sum()), n_conf_ok=int((conf & ~V).sum()), w_y=wy)


def anchor_bounds(g, s, r_V, tail=.01):
    """Identified interval for b from the tails of g: m = mean g on the lowest `tail` share of s (>= 1-eta),
    M = mean g on the highest share (<= psi):  b in [(r_V - m) / (1 - m), r_V / M]."""
    o = np.argsort(s); k = max(1, int(round(tail * len(s))))
    m, M = float(g[o[:k]].mean()), float(g[o[-k:]].mean())
    return dict(lo=(r_V - m) / (1 - m), hi=r_V / M if M > 0 else float('inf'), m=m, M=M)


# ------------------------------------------------------------------------------------------ stop rules (PROTOCOL 4)
def stop_rules(hw, hw_by_t, cf, cf_by_cut, an, hw_boot_b, hw_sd=0., cf_sd=0.):
    """The pre-declared Stage B stop rules S1-S6 (PROTOCOL.md section 4); hw_boot_b = (lo, hi) of the 95% interval.
    S2 tolerance = max(.03, 4 x bootstrap sd of that estimator's b): a range inside sampling noise is not instability
    (synthetic valid worlds, PROTOCOL section 7)."""
    return {
        'S1 HW vs CONF psi, eta within .10': abs(hw['psi'] - cf['psi']) <= .10 and abs(hw['eta'] - cf['eta']) <= .10,
        'S2 b stable over t (HW) and cutoff (CONF)': (max(hw_by_t) - min(hw_by_t) <= max(.03, 4 * hw_sd))
                                                     and (max(cf_by_cut) - min(cf_by_cut) <= max(.03, 4 * cf_sd)),
        'S3 HW residual <= .005': hw['max_abs_resid'] <= .005,
        'S4 psi + eta - 1 >= .2': hw['psi'] + hw['eta'] - 1 >= .2,
        'S5 b_HW in ANCHOR interval': an['lo'] <= hw['b'] <= an['hi'],
        'S6 HW b bootstrap 95% width <= .05': hw_boot_b[1] - hw_boot_b[0] <= .05,
    }


# ------------------------------------------------------------------------------------------ posterior and count
def step_posterior(g, V, psi, eta, clip=(.001, .999)):
    """pi_i = (g_i - (1-eta)) / (psi+eta-1), clipped; q_i = pi L1 / (pi L1 + (1-pi) L0) with
    L1 = psi^V (1-psi)^(1-V), L0 = (1-eta)^V eta^(1-V)."""
    pi = np.clip((g - (1 - eta)) / (psi + eta - 1), *clip)
    V = np.asarray(V, bool)
    L1 = np.where(V, psi, 1 - psi); L0 = np.where(V, 1 - eta, eta)
    q = pi * L1 / (pi * L1 + (1 - pi) * L0)
    return pi, q


def round_count(x, off):
    """k_a = round(x_a), clipped to [0, n_a]. NaN is an error, not 0 (REVIEW_1 minor)."""
    assert np.isfinite(x).all(), 'NaN count'
    assert (np.diff(off) > 0).all(), 'answer with no steps'
    return np.clip(np.rint(x).astype(int), 0, np.diff(off))


def count_from_q(q, off):
    return round_count(np.add.reduceat(q, off[:-1]), off)


def topk_flags(rank, off, k):
    """Flag the k_a highest-ranked steps of each answer (ties: earlier step first)."""
    F = np.zeros(off[-1], bool)
    for a, (lo, hi) in enumerate(zip(off[:-1], off[1:])):
        if k[a] > 0:
            o = lo + np.argsort(-rank[lo:hi], kind='stable')[:k[a]]
            F[o] = True
    return F


# ------------------------------------------------------------------------------------------ variant A (answer level)
def answer_features(X, off):
    """z_a: mean and max of each standardized global channel over the answer's steps, plus log n_a."""
    mean = np.add.reduceat(X, off[:-1], axis=0) / np.diff(off)[:, None]
    mx = np.maximum.reduceat(X, off[:-1], axis=0)
    return np.column_stack([mean, mx, np.log(np.diff(off))])


def eb_count(V, off, pi, psi, eta, Z, ans_fold, alpha=1.0, shuffle_seed=None, train_ans=None):
    """K~_a = (m_a - (1-eta) n_a) / (psi+eta-1) (noise-corrected PRM count, unbiased under the noise model);
    K^_a = exp(beta' z_a), Poisson GLM fitted out-of-fold on target clip(K~, 0, n);
    precision-weighted K*_a = (K~/s~^2 + K^/s^2) / (1/s~^2 + 1/s^2) with
    s~_a^2 = Var(K~_a - K_a) = sum_i [pi_i psi(1-psi) + (1-pi_i) eta(1-eta)] / (psi+eta-1)^2 (vote noise only, given Y;
    REVIEW_1 #3: the earlier v(1-v) form also counted Var(Y)),
    s^2 = mean (K~ - K^)^2 - mean s~^2 (floored at 1e-3). shuffle_seed: permute the targets across answers within
    each training set (A-SHUF control)."""
    n = np.diff(off); J = psi + eta - 1
    m = np.add.reduceat(np.asarray(V, float), off[:-1])
    Kt = (m - (1 - eta) * n) / J
    st2 = np.add.reduceat(pi * psi * (1 - psi) + (1 - pi) * eta * (1 - eta), off[:-1]) / J ** 2
    y = np.clip(Kt, 0, n)
    Zs = standardize(Z); Kh = np.full(len(n), np.nan)
    ok = np.ones(len(n), bool) if train_ans is None else train_ans
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for f in np.unique(ans_fold):
        tr = (ans_fold != f) & ok; yt = y[tr].copy()
        if rng is not None:
            yt = rng.permutation(yt)
        g = PoissonRegressor(alpha=alpha, max_iter=1000).fit(Zs[tr], yt)
        Kh[ans_fold == f] = g.predict(Zs[ans_fold == f])
    s2 = max(1e-3, float(np.mean((Kt - Kh) ** 2) - np.mean(st2)))
    Ks = (Kt / st2 + Kh / s2) / (1 / st2 + 1 / s2)
    return dict(K_tilde=Kt, K_hat=Kh, K_star=Ks, s_tilde2=st2, s_hat2=s2, k=round_count(Ks, off))


# ------------------------------------------------------------------------------------------ Stage B battery (shared)
CONF_CUTS = [(.05, .95), (.10, .90), (.20, .80)]
T_QUANTS = [.7, .8, .9]


def group_weights(groups, off, rng):
    """One question-group bootstrap draw as step weights."""
    u, inv = np.unique(groups, return_inverse=True)
    wg = rng.multinomial(len(u), np.full(len(u), 1 / len(u)))
    return np.repeat(wg[inv], np.diff(off)).astype(float)


def diagnose(off, p, s, g, h, groups, draws=200, seed=0):
    """Everything Stage B computes from (p, s, g): HW, its t-stability, CONF, its cutoff-stability, ANCHOR, a group
    bootstrap of HW / CONF (s and g held fixed) and the stop rules. Label-free by construction (no Y argument)."""
    V = p > .5; r_V = float(V.mean())
    hw = hui_walter(V, s > np.quantile(s, 1 - r_V), h)
    hw_t = {str(q): hui_walter(V, s > np.quantile(s, q), h)['b'] for q in T_QUANTS}
    cf = conf_mixture(s, p); cf.pop('w_y')
    cf_c = {f'{lo}/{hi}': conf_mixture(s, p, lo, hi)['b'] for lo, hi in CONF_CUTS}
    an = anchor_bounds(g, s, r_V)
    rng = np.random.default_rng(seed); bh, bc = {'psi': [], 'eta': [], 'b': []}, {'psi': [], 'eta': [], 'b': []}
    for _ in range(draws):
        w = group_weights(groups, off, rng)
        x = hui_walter(V, s > np.quantile(s, 1 - r_V), h, w=w, init=hw)
        y = conf_mixture(s, p, w=w)
        for k in bh:
            bh[k].append(x[k]); bc[k].append(y[k])
    q = lambda v: dict(lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975)), sd=float(np.std(v)))
    hb, cb = {k: q(v) for k, v in bh.items()}, {k: q(v) for k, v in bc.items()}
    rules = stop_rules(hw, list(hw_t.values()), cf, list(cf_c.values()), an, (hb['b']['lo'], hb['b']['hi']), hb['b']['sd'], cb['b']['sd'])
    return dict(r_V=r_V, HW=hw, HW_by_t=hw_t, CONF=cf, CONF_by_cut=cf_c, ANCHOR=an, HW_boot=hb, CONF_boot=cb,
                rules={k: bool(v) for k, v in rules.items()}, status='PASS' if all(rules.values()) else 'FAIL')
