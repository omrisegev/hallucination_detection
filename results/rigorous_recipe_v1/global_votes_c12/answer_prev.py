"""Data-free pieces of C12: global-threshold votes, kappa by moments, the Beta-Binomial per-answer count.
Imports only numpy/scipy/spectral_utils so the tests run fast."""
import numpy as np
from scipy.special import betaln

from spectral_utils.binary_view_estimation import rank_one_offdiag


def quantile_votes(x, q):
    """+1 where x is above its global (per-cell) q-quantile."""
    return np.where(x > np.quantile(x, q), 1., -1.)


def flat_posterior(V, psi, eta, prev):
    """Same formula as spectral_count_v1/spec_count.py:posterior."""
    psi, eta = np.clip(psi, 1e-4, 1 - 1e-4), np.clip(eta, 1e-4, 1 - 1e-4)
    lo = np.full(len(V), np.log(prev / (1 - prev)))
    for j in range(V.shape[1]):
        lo += np.where(V[:, j] > 0, np.log(psi[j] / (1 - eta[j])), np.log((1 - psi[j]) / eta[j]))
    return 1 / (1 + np.exp(-lo))


def cross_step_cov(Vc, off, min_lag=3):
    """Mean of outer(Vc_i, Vc_j) over ordered pairs i != j of the same answer with |i - j| >= min_lag (symmetric)."""
    K = Vc.shape[1]; T = np.zeros((K, K)); cnt = 0
    for a, b in zip(off[:-1], off[1:]):
        n = b - a
        if n <= min_lag:
            continue
        Va = Vc[a:b]; sa = Va.sum(0)
        Ta = np.outer(sa, sa) - Va.T @ Va
        npairs = n * (n - 1)
        for lag in range(1, min_lag):
            P = Va[:-lag].T @ Va[lag:]
            Ta -= P + P.T; npairs -= 2 * (n - lag)
        T += Ta; cnt += npairs
    return T / max(cnt, 1), int(cnt)


def kappa_moments(VG, off, anchor, min_lag=3):
    """rho = Var(pi_a) / (pi(1-pi)) from cross-step vs within-step group-vote covariance; kappa = 1/rho - 1."""
    Vc = VG - VG.mean(0)
    u = rank_one_offdiag(Vc.T @ Vc / len(Vc), anchor=anchor)
    R = np.outer(u, u)
    C, npairs = cross_step_cov(Vc, off, min_lag)
    rho = float((C * R).sum() / (R * R).sum())
    kappa = np.inf if rho <= 0 else 1. / min(rho, .999) - 1.
    return dict(rho=rho, kappa=float(kappa), pairs=npairs)


def poisson_binomial(p):
    pmf = np.array([1.])
    for pi in p:
        pmf = np.convolve(pmf, [1. - pi, pi])
    return pmf


def bb_expected_count(P, off, pibar, kappa):
    """E[m_a | votes] per answer when y ~ Bern(pi_a), pi_a ~ Beta(kappa pibar, kappa (1-pibar)); P are the flat
    posteriors computed with prior pibar. kappa = inf returns sum(P) per answer exactly."""
    sums = np.add.reduceat(P, off[:-1])
    if not np.isfinite(kappa):
        return sums
    al, be = kappa * pibar, kappa * (1 - pibar)
    out = np.empty(len(off) - 1)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        n = b - a; m = np.arange(n + 1)
        logw = betaln(al + m, be + n - m) - betaln(al, be) - (m * np.log(pibar) + (n - m) * np.log1p(-pibar))
        post = poisson_binomial(P[a:b]) * np.exp(logw - logw.max())
        out[j] = float((m * post).sum() / post.sum())
    return out
