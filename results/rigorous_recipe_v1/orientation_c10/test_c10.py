"""python test_c10.py - data-free checks of the C10 orientation rule."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R  # noqa: E402


def _group(n=4000, loads=(1., .8, .6, .7), seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    X = np.column_stack([l * a + rng.normal(size=n) for l in loads])
    return X, a


def test_planted_wrong_sign_is_flipped():
    X, a = _group()
    X[:, 2] = -X[:, 2]                                   # one member oriented the wrong way
    fl, u = R.group_flips(X, None, a)
    assert fl.tolist() == [False, False, True, False]


def test_consistent_group_unchanged():
    X, a = _group(seed=1)
    fl, _ = R.group_flips(X, None, a)
    assert not fl.any()


def test_anchor_fixes_global_sign():
    X, a = _group(loads=(1., .8, .6), seed=2)
    X[:, 1] = -X[:, 1]; X[:, 2] = -X[:, 2]               # majority disagrees with the anchor member 0
    fl, u = R.group_flips(X, 0, a)
    assert u[0] > 0 and fl.tolist() == [False, True, True]
    fl2, _ = R.group_flips(X, None, a)                   # without an anchor: fewest flips -> member 0 flipped
    assert fl2.tolist() == [True, False, False]


def test_residual_sign_free():
    X, a = _group(seed=3)
    S = np.cov(X.T); u = R.rank_one_offdiag(S, anchor=0)
    D = np.diag([1., -1., 1., -1.])
    assert abs(R.offdiag_residual(S, u) - R.offdiag_residual(D @ S @ D, D @ u)) < 1e-12


if __name__ == '__main__':
    test_planted_wrong_sign_is_flipped(); test_consistent_group_unchanged(); test_anchor_fixes_global_sign()
    test_residual_sign_free(); print('PASS')
