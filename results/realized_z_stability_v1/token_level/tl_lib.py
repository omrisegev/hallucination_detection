"""Token-level variants of chosen_surprisal (cs), realized_z (rz), realized_drv (rd). CPU, label-free.

Every pool-level table (expected excess / surprisal per token cell) is fit on the tokens of an UNLABELED pool
(the scored side, or the dev side for the frozen-table check). No labels are read in this module.

Step values come out in the STEPS row layout (all rows; PRMBench empty steps filled with the answer mean,
as build_bank.py), so they can replace raw16 columns 2 / 11 / 12 of ssl_data pools.
"""
import json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter

FLOOR = 1e-2; EMA_W = 16; ALPHA = 2.0 / (EMA_W + 1.0); WORST_M = 3
PS_EDGES = np.array([1, 2, 3, 4, 8, 16, 32])                    # token index within step -> 8 bins
PA_EDGES = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])   # token index within answer -> 11 bins
MIN_CELL = 50


class Tok:
    def __init__(self, path):
        z = np.load(path); self.info = json.loads(str(z['info']))
        for k in ('uids', 'step_off', 'nonempty', 'tok_off', 'span', 'rz_base', 'rd_base', 'cs_base',
                  'cs', 'ex', 've', 'cens', 'tid', 'pa', 'ps'):
            setattr(self, k, z[k])
        self.uids = self.uids.astype(str); self.cs = self.cs.astype(float); self.ex = self.ex.astype(float)
        self.ve = self.ve.astype(float)
        self.A = len(self.uids); self.S = len(self.span); self.T = len(self.cs)
        self.ans_of_step = np.repeat(np.arange(self.A), np.diff(self.step_off))
        # global token index of each step's span; token -> step row (-1 outside every step)
        base = self.tok_off[:-1][self.ans_of_step]
        self.ga = base + self.span[:, 0]; self.gb = base + self.span[:, 1]
        self.step_of_tok = np.full(self.T, -1, np.int64)
        n = self.gb - self.ga
        self.step_of_tok[np.repeat(self.ga, n) + _ranges(n)] = np.repeat(np.arange(self.S), n)
        self.ans_of_tok = np.repeat(np.arange(self.A), np.diff(self.tok_off))
        self.ntok = n
        # span expansion (spans may overlap in a few PRMBench answers, so a token can belong to several steps)
        self.x_tok = np.repeat(self.ga, n) + _ranges(n); self.x_step = np.repeat(np.arange(self.S), n)

    def tok_mask_answers(self, amask):
        return np.asarray(amask, bool)[self.ans_of_tok]


def _ranges(n):
    n = np.asarray(n, np.int64); tot = int(n.sum())
    if tot == 0: return np.zeros(0, np.int64)
    st = np.repeat(np.cumsum(n) - n, n)
    return np.arange(tot) - st


def cells(t, tf=False, tf_edges=None):
    """Token cell = (within-step bin) x (within-answer bin) [x token-id frequency tercile]."""
    c = np.digitize(np.maximum(t.ps, 0), PS_EDGES) * 16 + np.digitize(t.pa, PA_EDGES)
    if tf:
        c = c * 4 + np.digitize(tf_edges[1], tf_edges[0])
    return c


def tf_feature(t, fit_tok):
    """log frequency of each token id in the fitting pool (label-free), with tercile edges from the fitting pool."""
    cnt = np.bincount(t.tid[fit_tok], minlength=int(t.tid.max()) + 1)
    lf = np.log1p(cnt[t.tid]); e = np.quantile(lf[fit_tok], [1 / 3, 2 / 3])
    return e, lf


def fit_table(val, c, fit_tok):
    """Mean of val per cell over the fitting tokens (in-step tokens only); sparse cells -> global mean."""
    m = fit_tok & (fit_tok >= 0)
    cc = c[m]; v = val[m]; K = int(c.max()) + 1
    s = np.bincount(cc, v, K); k = np.bincount(cc, minlength=K)
    g = v.mean(); mu = np.where(k >= MIN_CELL, s / np.maximum(k, 1), g)
    return mu


def answer_std(x, off, m):
    out = np.zeros(len(x))
    for a, b in zip(off[:-1], off[1:]):
        ii = np.flatnonzero(m[a:b]) + a
        if len(ii):
            v = x[ii]; sd = v.std()
            if sd > 1e-12: out[ii] = (v - v.mean()) / sd
    return out


def fill_empty(x, t):
    x = x.copy()
    for j, (a, b) in enumerate(zip(t.step_off[:-1], t.step_off[1:])):
        ne = t.nonempty[a:b]
        if ne.all(): continue
        x[a:b][~ne] = np.nanmean(x[a:b][ne]) if ne.any() else 0.
    return x


def step_rz(t, ex, despike=True):
    """Pooled chosen-token z per step from (possibly shifted) per-token excess; as external_banks_v4.realized_z."""
    st = t.x_step; it = t.x_tok
    sex = np.bincount(st, ex[it], t.S); sve = np.bincount(st, t.ve[it], t.S); n = t.ntok.astype(float)
    z = np.where(n > 0, sex / np.sqrt(sve + n * FLOOR + (n == 0)), np.nan)
    ne = t.nonempty; out = np.full(t.S, np.nan)
    for a, b in zip(t.step_off[:-1], t.step_off[1:]):
        ii = np.flatnonzero(ne[a:b]) + a
        if not len(ii): continue
        v = z[ii]; sd = v.std(); v = np.zeros_like(v) if sd <= 1e-12 else (v - v.mean()) / sd
        if despike and len(v) > 1:
            v = v.copy(); v[0] = v[1:].mean(); sd = v.std(); v = np.zeros_like(v) if sd <= 1e-12 else (v - v.mean()) / sd
        out[ii] = v
    return fill_empty(out, t)


def step_top(t, val, k=10):
    """Mean of the largest min(k, n) token values per step (bank Top10)."""
    st = t.x_step; v = val[t.x_tok]
    o = np.lexsort((-v, st)); st_s = st[o]; v_s = v[o]
    first = np.r_[0, np.flatnonzero(np.diff(st_s)) + 1]; rank = np.arange(len(st_s)) - np.repeat(first, np.diff(np.r_[first, len(st_s)]))
    keep = rank < k
    s = np.bincount(st_s[keep], v_s[keep], t.S); c = np.bincount(st_s[keep], minlength=t.S)
    out = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return fill_empty(out, t)


def step_drv(t, val, init='x0', warmup=0, reset='answer', rise_shift=None):
    """realized_drv: EMA16 of the token series -> positive first difference -> mean of the 3 largest rises per step.
    init: 'x0' (bank: EMA starts at the first token), 'median' (answer median of the series), 'mean'.
    warmup: rises of the first `warmup` tokens of the answer are set to 0 (excluded from the readout).
    reset: 'answer' (bank: one EMA per answer, carried across steps) or 'step' (EMA restarted at each step with init).
    rise_shift: optional per-token value subtracted from the rises before the readout (pool expectation)."""
    rises = np.zeros(t.T)
    for j in range(t.A):
        a, b = t.tok_off[j], t.tok_off[j + 1]
        x = val[a:b]
        if len(x) < 2 or not np.isfinite(x).all() or x.std() <= 1e-12: continue   # bank: dead column -> 0
        if reset == 'answer':
            segs = [(0, len(x))]
        else:
            sa, sb = t.step_off[j], t.step_off[j + 1]
            segs = [(int(t.span[s, 0]), int(t.span[s, 1])) for s in range(sa, sb) if t.span[s, 1] > t.span[s, 0]]
        lvl = {'x0': None, 'median': np.median(x), 'mean': x.mean()}[init]
        r = np.zeros(len(x))
        for lo, hi in segs:
            seg = x[lo:hi]
            if not len(seg): continue
            y0 = seg[0] if lvl is None else lvl
            y, _ = lfilter([ALPHA], [1.0, -(1.0 - ALPHA)], seg, zi=[(1.0 - ALPHA) * y0])
            prev = np.r_[y0 if lvl is not None else y[0], y[:-1]]
            r[lo:hi] = np.maximum(y - prev, 0.0)
        if warmup: r[:warmup] = 0.0
        rises[a:b] = r
    if rise_shift is not None: rises = rises - rise_shift
    return step_top(t, rises, k=WORST_M), rises
