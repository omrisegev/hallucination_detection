"""Unit checks for the sign-identifiability test (no real data, no labels). python test_sign.py"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location('dus_run', HERE / 'run.py')
R = importlib.util.module_from_spec(_s); sys.modules['dus_run'] = R; _s.loader.exec_module(R)


def test_sums_formula_matches_corrcoef():
    rng = np.random.default_rng(1); n = rng.integers(3, 12, 200); off = np.r_[0, np.cumsum(n)]
    s = rng.normal(size=off[-1]); X = np.column_stack([s + rng.normal(size=off[-1]) * k for k in (.5, 2, 8)])
    A = len(n); Wi = np.ones((1, A))
    Sx = np.add.reduceat(X, off[:-1], axis=0); Sxx = np.add.reduceat(X * X, off[:-1], axis=0)
    Sxs = np.add.reduceat(X * s[:, None], off[:-1], axis=0)
    N, Ts, Tss = Wi @ n, Wi @ np.add.reduceat(s, off[:-1]), Wi @ np.add.reduceat(s * s, off[:-1])
    r = (N[:, None] * (Wi @ Sxs) - (Wi @ Sx) * Ts[:, None]) / np.sqrt(((N[:, None] * (Wi @ Sxx) - (Wi @ Sx) ** 2) * (N * Tss - Ts ** 2)[:, None]))
    assert np.allclose(r[0], [np.corrcoef(X[:, j], s)[0, 1] for j in range(3)])


def test_drop_behaviour():
    rng = np.random.default_rng(2); n = rng.integers(3, 12, 400); off = np.r_[0, np.cumsum(n)]
    s = rng.normal(size=off[-1])
    strong = s + rng.normal(size=off[-1]); neg = -s + rng.normal(size=off[-1])
    nulls = rng.normal(size=(off[-1], 40))
    X = np.column_stack([strong, neg, nulls])
    d = R.sign_unidentified(X, s, off, np.arange(X.shape[1]))
    assert not d[0] and not d[1], 'clearly signed columns must be kept (either sign)'
    assert .85 <= d[2:].mean() <= 1., f'null columns should mostly be dropped (~95%): {d[2:].mean()}'
    assert np.array_equal(d, R.sign_unidentified(X, s, off, np.arange(X.shape[1]))), 'deterministic'


if __name__ == '__main__':
    test_sums_formula_matches_corrcoef(); test_drop_behaviour(); print('test_sign OK')
