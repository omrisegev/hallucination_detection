"""Shared helpers for rigorous_recipe_v1 (plan: docs/experiments/RIGOROUS_RECIPE_PLAN_2026-11-04_HE.md).

One cell = one PRM x one benchmark. Every fit uses that cell only; labels are used only to score and in functions
whose name starts with `label_`.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
ROOT = Path(__file__).resolve().parents[2]
BUNDLE = Path(os.environ['COLLECTION_DATA']) / 'auto_raw_plus_z_bundle' / 'inputs'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


A18 = _load('rr_auto18_run', ROOT / 'results/auto18_spectral_v1/run.py')
E, S8, M, SC, K, S1 = A18.E, A18.S8, A18.M, A18.SC, A18.K, A18.S1
from spectral_utils.binary_view_estimation import dawid_skene_binary  # noqa: E402
from spectral_utils.fusion_utils import detect_dependent_groups  # noqa: E402


# ---------------------------------------------------------------------------------------------- data
class Cell:
    """Everything one PRMBench cell needs, aligned and checked against E.load."""

    def __init__(self, prm):
        c = E.load('prmbench', prm)
        self.c, self.off, self.prm = c, c.off, prm
        _, self.ans_eval = K.eval_rows(c, 'prmbench')
        self.Z = E.channels(c, 'N16')                                    # stored answer-z channels
        self.zp = E.answer_z(c.arms[K.prm_arm(c)], c.off)
        A = np.load(A18.RC.DATA / f'ABL5_SCORES_{prm}.npz')
        assert np.array_equal(A['offsets'], c.off)
        self.rawp = 1. - A['reward']                                     # PRM error probability
        B = np.load(BUNDLE / f'INPUTS_{prm}.npz')
        assert np.array_equal(B['offsets'], c.off) and np.array_equal(B['step_error'].astype(bool), c.err.astype(bool))
        assert np.abs(B['X34'][:, 1:17] - self.Z).max() < 1e-5 and np.abs(B['X34'][:, 0] - self.zp).max() < 1e-5
        self.logit = B['raw17'][:, 0].astype(float)                     # log((1-r)/r)
        self.G16 = B['X34'][:, 18:34].astype(float)                     # global rank->normal of the raw channels
        self.digit_active = B['digit_active'].astype(bool)              # (n, 3), for the last three channels
        self.names16 = [str(x)[4:] for x in B['names34'][18:34]]
        self.keep = c.keep.astype(bool)
        self.err = c.err.astype(bool)
        self.aid = np.repeat(np.arange(len(c.off) - 1), np.diff(c.off))


def center_global(x, off, active=None):
    """Subtract each answer's mean (over active steps), then divide by ONE global SD of the centered values.
    Inactive steps are 0. A fixed per-cell scale, so the class-conditional law is not rescaled per answer."""
    x = np.asarray(x, float)
    act = np.ones(len(x), bool) if active is None else np.asarray(active, bool)
    aid = np.repeat(np.arange(len(off) - 1), np.diff(off))
    na = len(off) - 1
    cnt = np.bincount(aid, act.astype(float), na)
    mu = np.bincount(aid, np.where(act, x, 0.), na) / np.maximum(cnt, 1)
    out = np.where(act, x - mu[aid], 0.)
    sd = out[act].std()
    return out / max(sd, 1e-12)


def center_channels(cell):
    cols = []
    for j in range(16):
        act = cell.digit_active[:, j - 13] if j >= 13 else None
        cols.append(center_global(cell.G16[:, j], cell.off, act))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------------------------- method
def lsml(X, anchor):
    s, d = S8.fit(X, anchor=anchor)
    return s, np.asarray(d['c'], int), d


def votes(cell, X, s, absolute):
    """+1 = error. Column 0 is the anchor (not reoriented). `absolute` maps column -> boolean vote (fixed
    classifier, e.g. PRM p > .5); all other columns get the GAP vote after orienting by corr with s."""
    V = np.empty(X.shape)
    for j in range(X.shape[1]):
        if j in absolute:
            V[:, j] = np.where(absolute[j], 1., -1.)
            continue
        x = X[:, j]
        if j > 0 and np.corrcoef(x, s)[0, 1] < 0:
            x = -x
        V[:, j] = np.where(S8.gap_flags(cell.c, x), 1., -1.)
    return V


def group_votes(V, g):
    groups = np.unique(g[g >= 0])
    VG = np.column_stack([np.where(V[:, g == k].mean(1) > 0, 1., -1.) for k in groups])
    return VG, groups, int(np.flatnonzero(groups == g[0])[0])


def spectral_count(cell, VG, anchor_group, s):
    p, prev = A18.spectral(VG, anchor_group)
    k = np.maximum(1, np.rint(np.add.reduceat(p, cell.off[:-1]))).astype(int)
    return E.topk_flags(s, cell.off, k), p, prev


def stats(cell, score, F):
    c = cell.c
    wa = E.per_answer_auc(c.err, score, c.off, None); wa[~cell.ans_eval] = np.nan
    return wa, E.counts_by_answer(c, F) * cell.ans_eval[:, None]


def point(cell, st, F):
    off = cell.off
    ka = cell.keep[off[:-1]] & cell.ans_eval
    kf = np.add.reduceat((F & cell.keep).astype(int), off[:-1])
    tk = np.add.reduceat((cell.err & cell.keep).astype(int), off[:-1])
    return dict(**S8.point(cell.c, st), flags_over_errors=float(kf[ka].sum() / tk[ka].sum()))


# ---------------------------------------------------------------------------------------------- label-free checks
def rank1_offblock(X, g):
    """Relative residual of a rank-1 fit v v^T to the BETWEEN-group correlations (alternating least squares)."""
    R = np.corrcoef(X.T); mask = g[:, None] != g[None, :]
    v = np.full(R.shape[0], .3)
    for _ in range(300):
        for i in range(len(v)):
            js = np.flatnonzero(mask[i])
            if len(js):
                v[i] = (R[i, js] @ v[js]) / (v[js] @ v[js] + 1e-12)
    return float((((R - np.outer(v, v))[mask]) ** 2).sum() / (R[mask] ** 2).sum())


def k_stability(cell, X, g_full, reps, seed=0):
    from sklearn.metrics import adjusted_rand_score
    off = cell.off; na = len(off) - 1; rng = np.random.default_rng(seed)
    Kb, _, _, _, curve = detect_dependent_groups([X[:, j] for j in range(X.shape[1])], return_curve=True)
    Ks, aris = [], []
    for _ in range(reps):
        pick = rng.integers(0, na, na)
        idx = np.concatenate([np.arange(off[a], off[a + 1]) for a in pick])
        kb, cb, _, _ = detect_dependent_groups([X[idx, j] for j in range(X.shape[1])])
        Ks.append(int(kb)); aris.append(float(adjusted_rand_score(g_full, cb)))
    return dict(K=int(Kb), curve=[(int(k), float(r)) for k, r, _ in curve], boot_K=Ks,
                ari_median=float(np.median(aris)), ari_min=float(np.min(aris)))


def q_curve(cell, X, s, g, absolute, qs=(.5, .6, .7, .8, .9)):
    """Diagnostic only: spectral prevalence when every non-absolute view votes by a global per-cell quantile."""
    out = []
    for q in qs:
        V = np.empty(X.shape)
        for j in range(X.shape[1]):
            if j in absolute:
                V[:, j] = np.where(absolute[j], 1., -1.); continue
            x = X[:, j]
            if j > 0 and np.corrcoef(x, s)[0, 1] < 0:
                x = -x
            V[:, j] = np.where(x > np.quantile(x, q), 1., -1.)
        VG, _, ag = group_votes(V, g)
        out.append((q, float(M.spectral_binary(VG, anchor=ag)['prevalence'])))
    return out


def lag_profile(cell, V, lags=(1, 2, 3, 4)):
    """Mean over columns of the within-answer lag-L correlation of V (labels: pass err as a column)."""
    V = np.atleast_2d(V.T).T.astype(float)
    pos = np.arange(len(cell.aid)) - cell.off[cell.aid]
    out = []
    for L in lags:
        i = np.flatnonzero(np.r_[cell.aid[L:] == cell.aid[:-L], np.zeros(L, bool)])
        j = i + L
        r = [np.corrcoef(V[i, k], V[j, k])[0, 1] for k in range(V.shape[1]) if V[i, k].std() > 0 and V[j, k].std() > 0]
        out.append(float(np.mean(r)))
    del pos
    return out


def dsem_prev(VG, anchor_group):
    return float(dawid_skene_binary(VG, anchor=anchor_group)['prevalence'])


# ---------------------------------------------------------------------------------------------- label diagnostics
def label_cond_mean_by_answer_errfrac(cell, x, bins=((0, .15), (.15, .35), (.35, 1.01))):
    ne = np.add.reduceat(cell.err.astype(int), cell.off[:-1]); fr = (ne / np.diff(cell.off))[cell.aid]
    return [float(x[cell.err & (fr >= lo) & (fr < hi)].mean()) for lo, hi in bins]


def label_truth(cell):
    keep, err, aid = cell.keep, cell.err, cell.aid
    pair = np.r_[False, aid[1:] == aid[:-1]] & keep & np.r_[False, keep[:-1]]
    ep, en = np.r_[False, err[:-1]][pair], err[pair]
    return dict(prevalence=float(err[keep].mean()), a=float(en[ep].mean()), b=float(en[~ep].mean()))


def build_R1(cell):
    """Stage-1 rung R1 (chosen by Omri 2026-11-04): [zp, raw p global std, answer-z of the global rank->normal
    channels]; the raw PRM votes p > .5."""
    Zr = np.column_stack([E.answer_z(cell.G16[:, j], cell.off) for j in range(16)])
    X = np.column_stack([cell.zp, (cell.rawp - cell.rawp.mean()) / cell.rawp.std(), Zr])
    return X, {1: cell.rawp > .5}


def label_ece(p, err, keep, bins=10):
    p, y = p[keep], err[keep].astype(float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(edges, p, 'right') - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))
