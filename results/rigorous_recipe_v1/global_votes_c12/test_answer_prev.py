"""python test_answer_prev.py - simulation checks with known per-answer error rates (truth used only here)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import answer_prev as A  # noqa: E402
from spectral_utils.binary_view_estimation import spectral_binary  # noqa: E402


def sim(pibar=.2, kappa=4., nA=3000, nmean=12, m=5, mu=1.2, seed=0):
    rng = np.random.default_rng(seed)
    ns = np.maximum(2, rng.poisson(nmean, nA)); off = np.r_[0, np.cumsum(ns)]
    pa = rng.beta(kappa * pibar, kappa * (1 - pibar), nA) if np.isfinite(kappa) else np.full(nA, pibar)
    y = rng.random(off[-1]) < np.repeat(pa, ns)
    X = y[:, None] * mu + rng.normal(size=(off[-1], m))
    V = np.where(X > mu / 2, 1., -1.)                      # absolute (global) votes, conditionally independent
    return V, y, off


def test_pooled_spectral_unbiased_under_answer_heterogeneity():
    for kappa in (np.inf, 4., 1.):
        V, y, _ = sim(kappa=kappa)
        assert abs(spectral_binary(V, 0)['prevalence'] - y.mean()) < .02, kappa


def test_kappa_moments_recovers_rho():
    for kappa in (4., 1.5):
        V, y, off = sim(kappa=kappa, nA=6000)
        r = A.kappa_moments(V, off, 0, min_lag=3)
        assert abs(r['rho'] - 1 / (kappa + 1)) < .05, (kappa, r)
    V, y, off = sim(kappa=np.inf, nA=6000)
    assert abs(A.kappa_moments(V, off, 0)['rho']) < .02


def test_bb_count_limits_and_gain():
    V, y, off = sim(kappa=1.5, nA=3000)
    sp = spectral_binary(V, 0); pi = float(sp['prevalence'])
    P = A.flat_posterior(V, sp['psi'], sp['eta'], pi)
    assert np.allclose(A.bb_expected_count(P, off, pi, np.inf), np.add.reduceat(P, off[:-1]))
    assert np.allclose(A.bb_expected_count(P, off, pi, 1e9), np.add.reduceat(P, off[:-1]), atol=1e-5)
    kap = A.kappa_moments(V, off, 0)['kappa']
    true = np.add.reduceat(y.astype(float), off[:-1])
    flat = np.abs(np.rint(np.add.reduceat(P, off[:-1])) - true).mean()
    bb = np.abs(np.rint(A.bb_expected_count(P, off, pi, kap)) - true).mean()
    assert bb < flat, (bb, flat)


def test_cross_step_cov_matches_bruteforce():
    rng = np.random.default_rng(5); off = np.array([0, 6, 7, 15]); Vc = rng.normal(size=(15, 3))
    T, cnt = np.zeros((3, 3)), 0
    for a, b in zip(off[:-1], off[1:]):
        for i in range(a, b):
            for j in range(a, b):
                if abs(i - j) >= 3: T += np.outer(Vc[i], Vc[j]); cnt += 1
    C, c2 = A.cross_step_cov(Vc, off, 3)
    assert c2 == cnt and np.allclose(C, T / cnt)


if __name__ == '__main__':
    test_cross_step_cov_matches_bruteforce(); test_pooled_spectral_unbiased_under_answer_heterogeneity()
    test_kappa_moments_recovers_rho(); test_bb_count_limits_and_gain(); print('PASS')
