"""python test_common.py  - checks for the stage helpers that need no data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rr_common as C  # noqa: E402


def test_center_global():
    rng = np.random.default_rng(0)
    off = np.array([0, 3, 7, 12])
    x = rng.normal(size=12) + np.repeat([5., -2., 10.], np.diff(off))
    out = C.center_global(x, off)
    for a, b in zip(off[:-1], off[1:]):
        assert abs(out[a:b].mean()) < 1e-12                     # answer-centered
    assert abs(out.std() - 1) < 1e-12                           # one global scale
    # within an answer the order is kept and ratios of differences are kept (no per-answer rescale)
    d0 = np.diff(x[0:3]) / np.diff(out[0:3]); d1 = np.diff(x[3:7]) / np.diff(out[3:7])
    assert np.allclose(d0, d0[0]) and np.allclose(d1, d0[0])


def test_center_global_inactive():
    off = np.array([0, 4]); x = np.array([1., 3., 100., 5.]); act = np.array([True, True, False, True])
    out = C.center_global(x, off, act)
    assert out[2] == 0 and abs(out[act].mean()) < 1e-12


if __name__ == '__main__':
    test_center_global(); test_center_global_inactive(); print('PASS')
