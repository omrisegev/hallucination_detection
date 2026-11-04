"""python test_mixture.py - synthetic recovery checks for rr_mixture."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rr_mixture as MX  # noqa: E402


def sim(n=40000, K=5, pi=.2, factor=0., seed=0, answers=None):
    rng = np.random.default_rng(seed)
    if answers is None:
        y = rng.random(n) < pi; off = None
    else:
        n_a = rng.integers(5, 15, answers); off = np.r_[0, np.cumsum(n_a)]
        pa = rng.beta(2, 8, answers); y = rng.random(off[-1]) < np.repeat(pa, n_a); n = off[-1]
    d = np.linspace(.8, 1.6, K); lam = np.full(K, factor)
    X = y[:, None] * d + rng.normal(size=(n, 1)) * lam + rng.normal(size=(n, K))
    return X, y, off


def test_m0_recovers_prevalence():
    X, y, _ = sim()
    r = MX.fit_best(X, 0, model='M0'); assert abs(r['prev'] - y.mean()) < .02, r['prev']


def test_factor_breaks_m0_not_m1():
    """One common factor not parallel to the class direction: M0 is biased, M1 recovers pi and wins on BIC."""
    X, y, _ = sim(factor=0.)
    f = np.random.default_rng(1).normal(size=len(X)); X = X + np.outer(f, [1.2, -1.2, 1.2, -1.2, 0.])
    r0 = MX.fit_best(X, 0, model='M0'); r1 = MX.fit_best(X, 0, model='M1')
    assert abs(r1['prev'] - y.mean()) < .03, r1['prev']
    assert abs(r0['prev'] - y.mean()) > abs(r1['prev'] - y.mean())
    assert r1['bic'] < r0['bic']


def test_m2_answer_prior_runs():
    X, y, off = sim(answers=4000, factor=.6)
    r = MX.fit_best(X, 0, off=off, model='M2'); assert abs(r['prev'] - y.mean()) < .03 and r['kappa'] > 0


if __name__ == '__main__':
    test_m0_recovers_prevalence(); test_factor_breaks_m0_not_m1(); test_m2_answer_prior_runs(); print('PASS')
