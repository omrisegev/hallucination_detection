"""Data-free, label-free per-channel vote rules for the C10 vote layer (threshold study, topic B).

Every function sees one channel's continuous values (already C10-oriented: higher = more error-like) and, for the
per-answer rules, the answer offsets. None takes labels. Imports numpy only, so test_rules.py runs fast.
Votes are +1 (error) / -1.
"""
import numpy as np


# ------------------------------------------------------------------------------------------ 1. two-component mixture
def _hist(x, bins=2000):
    lo, hi = float(x.min()), float(x.max())
    h, e = np.histogram(x, bins=bins, range=(lo, hi if hi > lo else lo + 1e-9))
    return (e[:-1] + e[1:]) / 2, h.astype(float)


def gmm2(x, tied=False, inits=(.5, .8, .95), iters=2000, tol=1e-10, bins=2000):
    """1-D two-Gaussian EM on a fine histogram (bin width = range/2000; exact EM on the binned data).
    Starts: split at the 50/80/95% quantile. Returns (best fit by log-likelihood, all fits). Components sorted by mean;
    pi[1] is the weight of the upper (error-like) component."""
    c, h = _hist(np.asarray(x, float), bins)
    m = h > 0; c, h = c[m], h[m]; N = h.sum()
    out = []
    for q in inits:
        t = np.quantile(x, q); up = c > t
        if not up.any() or up.all():
            continue
        pi = np.array([h[~up].sum(), h[up].sum()]) / N
        mu = np.array([(h * c)[~up].sum() / h[~up].sum(), (h * c)[up].sum() / h[up].sum()])
        var = np.array([(h * (c - mu[0]) ** 2)[~up].sum() / h[~up].sum(), (h * (c - mu[1]) ** 2)[up].sum() / h[up].sum()])
        if tied:
            var[:] = (pi * var).sum()
        var = np.maximum(var, 1e-6); prev = -np.inf
        for it in range(iters):
            lp = np.log(pi) - .5 * np.log(var) - .5 * (c[:, None] - mu) ** 2 / var
            mx = lp.max(1, keepdims=True); r = np.exp(lp - mx); s = r.sum(1, keepdims=True)
            ll = float((h * (mx[:, 0] + np.log(s[:, 0]))).sum())
            r = r / s * h[:, None]; nk = r.sum(0)
            if (nk < 1e-9 * N).any():
                break
            pi = nk / N; mu = (r * c[:, None]).sum(0) / nk
            var = (r * (c[:, None] - mu) ** 2).sum(0) / nk
            if tied:
                var[:] = (r * (c[:, None] - mu) ** 2).sum() / N
            var = np.maximum(var, 1e-6)
            if ll - prev < tol * abs(ll):
                break
            prev = ll
        o = np.argsort(mu)
        out.append(dict(pi=pi[o], mu=mu[o], sd=np.sqrt(var[o]), ll=ll, init=q, iters=it))
    if not out:                                   # every quantile split empty (heavily tied channel): no upper class
        m0, s0 = float(np.mean(x)), float(max(np.std(x), 1e-6))
        out.append(dict(pi=np.array([1 - 1e-12, 1e-12]), mu=np.array([m0, m0]), sd=np.array([s0, s0]), ll=-np.inf, init=None, iters=0))
    best = max(out, key=lambda d: d['ll'])
    return best, out


def gmm_post_hi(x, f):
    lp = np.log(f['pi']) - np.log(f['sd']) - .5 * ((np.asarray(x, float)[:, None] - f['mu']) / f['sd']) ** 2
    return 1. / (1. + np.exp(np.clip(lp[:, 0] - lp[:, 1], -700, 700)))


def gmm_votes(x, f, tau=.5):
    """Posterior of the upper component > tau, restricted to x above the lower mean (an unequal-variance fit can give
    the wide component a second region in the far LOW tail; that region is not error-like and is excluded)."""
    return np.where((gmm_post_hi(x, f) > tau) & (x > f['mu'][0]), 1., -1.)


# ------------------------------------------------------------------------------------------ 2. Otsu / density valley
def otsu_threshold(x, bins=512):
    lo, hi = np.quantile(x, [.001, .999])
    h, e = np.histogram(np.clip(x, lo, hi), bins=bins, range=(lo, hi))
    p = h / h.sum(); c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(p); mu = np.cumsum(p * c); mt = mu[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        sb = (mt * w0 - mu) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = -1
    return float(e[int(np.argmax(sb)) + 1])


def valley_threshold(x, bins=512, depth=.9):
    """Binned Gaussian KDE (Silverman bandwidth). Threshold = density minimum between the two highest modes when that
    minimum is below depth * the lower of the two peaks; None when the channel is unimodal by this test."""
    x = np.asarray(x, float); lo, hi = np.quantile(x, [.001, .999])
    h, e = np.histogram(np.clip(x, lo, hi), bins=bins, range=(lo, hi)); c = (e[:-1] + e[1:]) / 2
    sd = min(x.std(), (np.quantile(x, .75) - np.quantile(x, .25)) / 1.349)
    bw = .9 * max(sd, 1e-9) * len(x) ** (-.2); bwb = bw / (c[1] - c[0])
    k = np.arange(-int(4 * bwb) - 1, int(4 * bwb) + 2); ker = np.exp(-.5 * (k / max(bwb, 1e-9)) ** 2)
    d = np.convolve(h, ker / ker.sum(), mode='same')
    pk = np.flatnonzero((d[1:-1] > d[:-2]) & (d[1:-1] >= d[2:])) + 1
    if len(pk) < 2:
        return None
    top = np.sort(pk[np.argsort(-d[pk])[:2]])
    i = top[0] + int(np.argmin(d[top[0]:top[1] + 1]))
    if d[i] >= depth * min(d[top[0]], d[top[1]]):
        return None
    return float(c[i])


# ------------------------------------------------------------------------------------------ 3. rate-setting rules
def quantile_votes(x, rate):
    """Global (per-cell) rate: +1 for the top `rate` share of the cell's values."""
    return np.where(x > np.quantile(x, 1. - rate), 1., -1.)


def answer_fraction_k(off, rate):
    return np.rint(rate * np.diff(off)).astype(int)


# ------------------------------------------------------------------------------------------ 4. Youden against a posterior
def youden_threshold(x, p):
    """Threshold maximizing the soft Youden J = sum p 1[x>=t] / sum p - sum (1-p) 1[x>=t] / sum (1-p).
    Under a two-class model with monotone likelihood ratio the maximizer is where the class densities cross, which
    does not depend on the prevalence (unlike the posterior = .5 cut)."""
    o = np.argsort(-x, kind='stable'); xs = x[o]
    P = np.cumsum(p[o]); Q = np.cumsum(1. - p[o])
    J = P / P[-1] - Q / Q[-1]
    valid = np.r_[xs[:-1] > xs[1:], True]
    i = int(np.argmax(np.where(valid, J, -np.inf)))
    return float(xs[i]), float(J[i])


# ------------------------------------------------------------------------------------------ 5. GAP variants
def answer_z(x, off):
    out = np.zeros(len(x))
    for a, b in zip(off[:-1], off[1:]):
        v = x[a:b]; out[a:b] = (v - v.mean()) / max(v.std(), 1e-8)
    return out


def gap_k(z, off, cap=True, crit=None):
    """GAP count per answer on per-answer z: k = position of the largest gap among the top km sorted values,
    km = min(ceil(n/2), n-1) (cap=True, the C10 rule) or n-1 (cap=False). With crit (array indexed by n), the answer
    flags k steps only when its largest gap exceeds crit[n], otherwise 0. n == 1: k = 1 without crit (C10), 0 with."""
    k = np.zeros(len(off) - 1, int); G = np.full(len(off) - 1, np.nan)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        m = b - a
        if m == 1:
            k[j] = 1 if crit is None else 0; continue
        zz = np.sort(z[a:b])[::-1]; km = min(int(np.ceil(m / 2)), m - 1) if cap else m - 1
        gaps = zz[:km] - zz[1:km + 1]; i = int(np.argmax(gaps)); G[j] = gaps[i]
        k[j] = i + 1 if (crit is None or gaps[i] > crit[m]) else 0
    return k, G


def gap_null(pool, ns, alphas, B=1000, seed=0, cap=True):
    """Label-free null for the largest-gap statistic: n values drawn iid from the cell's own pooled values of the
    channel, standardized as in answer_z (pool=None: iid standard Gaussian draws, parameter-free).
    Returns {alpha: crit array indexed by n}."""
    rng = np.random.default_rng(seed); nmax = int(max(ns))
    crit = {a: np.full(nmax + 1, np.inf) for a in alphas}
    for n in sorted(set(int(v) for v in ns)):
        if n < 2:
            continue
        S = rng.standard_normal((B, n)) if pool is None else rng.choice(pool, size=(B, n), replace=True)
        S = (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-8)
        S = -np.sort(-S, axis=1); km = min(int(np.ceil(n / 2)), n - 1) if cap else n - 1
        Gn = (S[:, :km] - S[:, 1:km + 1]).max(1)
        for a in alphas:
            crit[a][n] = np.quantile(Gn, 1. - a)
    return crit
