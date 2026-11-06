"""Unit tests for markov.py (synthetic, label-free estimators against known truth).  python test_markov.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import markov as MK  # noqa: E402

rng = np.random.default_rng(0)


def chain(nA, a, b, pi1, nmean=10):
    n = np.maximum(2, rng.poisson(nmean, nA)); off = np.r_[0, np.cumsum(n)]; y = np.zeros(off[-1], bool)
    for j in range(nA):
        y[off[j]] = rng.random() < pi1
        for t in range(off[j] + 1, off[j + 1]):
            y[t] = rng.random() < (a if y[t - 1] else b)
    return y, off, n


def test_perm_exact():
    x = rng.normal(size=(60, 3)); off = np.array([0, 5, 9, 20, 22, 40, 60]); u = np.array([.5, -.2, .9])
    for L in (1, 2, 3):
        for od in (False, True):
            S, cnt = MK.per_answer_perm(x, off, u, L, od)
            mc = np.zeros(len(off) - 1)
            R = 4000
            for _ in range(R):
                xp = x.copy()
                for a, e in zip(off[:-1], off[1:]):
                    xp[a:e] = x[a:e][rng.permutation(e - a)]
                mc += MK.per_answer_lag(xp, off, u, L, od)[0]
            mc /= R
            assert np.allclose(S, mc, atol=.08 * np.abs(S).max() + 1e-9), (L, od, S, mc)
    print('permutation expectation = Monte Carlo average: PASS')


def test_plain_and_corrected_recover_lambda():
    a, b = .45, .12; lam = a - b; pinf = b / (1 - lam)
    y, off, n = chain(6000, a, b, pinf)
    K = 5; psi = np.array([.7, .65, .8, .6, .75]); eta = np.array([.85, .8, .75, .9, .8])
    V = np.where(y[:, None], np.where(rng.random((len(y), K)) < psi, 1., -1.), np.where(rng.random((len(y), K)) < eta, -1., 1.))
    x = V - V.mean(0)
    delta = psi + eta - 1; bb = 2 * pinf - 1; u = delta * np.sqrt(1 - bb * bb)
    r1, r2 = MK.rho(x, off, u, 1), MK.rho(x, off, u, 2)
    assert abs(r1 - lam) < .03 and abs(r2 - lam ** 2) < .03, (r1, r2, lam)
    r1o = MK.rho(x, off, u, 1, offdiag=True)
    assert abs(r1o - lam) < .04, r1o
    p1 = MK.rho(x, off, u, 1, perm=True)
    lc, clip = MK.corrected_lambda(r1 - p1, n)
    assert abs(lc - lam) < .05 and not clip, (lc, lam)
    print(f'plain rho1 {r1:.3f} rho2 {r2:.3f} offdiag {r1o:.3f} corrected {lc:.3f} (true lambda {lam:.3f}): PASS')


def test_moments_to_chain():
    a, b, pi1 = .42, .12, .05
    y, off, n = chain(20000, a, b, pi1)
    lam = a - b
    ah, bh, pinf, clip = MK.chain_from_moments(lam, y.mean(), y[off[:-1]].mean(), n)
    assert abs(ah - a) < .02 and abs(bh - b) < .01 and not clip, (ah, bh)
    print(f'length equation: a {ah:.3f} b {bh:.3f} (true {a} {b}): PASS')


def test_mbar_limits():
    n = np.array([3, 7, 12])
    assert MK.mbar(0., n, 1) == 0. and abs(MK.mbar(1., n, 1) - 1.) < 1e-12
    print('mbar limits: PASS')


def test_design_effect():
    u = np.array([.4, .3, .5]); w = np.array([1., .5, 2.])
    C0 = np.outer(u, u) + np.diag([.6, .7, .5])
    assert abs(MK.design_effect(C0, u, w) - 1.) < 1e-12
    C0b = C0 + .1 * (np.ones((3, 3)) - np.eye(3))
    assert MK.design_effect(C0b, u, w) > 1.
    print('design effect: PASS')


if __name__ == '__main__':
    test_perm_exact(); test_plain_and_corrected_recover_lambda(); test_moments_to_chain(); test_mbar_limits(); test_design_effect()
    print('ALL PASS')
