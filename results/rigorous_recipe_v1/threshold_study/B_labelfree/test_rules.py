"""Simulation checks for rules.py (no data, no labels from the benchmarks). python test_rules.py"""
import numpy as np
import rules as RU

rng = np.random.default_rng(0)
# 1. GMM recovers a true mixing weight; Otsu on a unimodal Gaussian cuts near the median (degenerate 50% rate)
for w in (.1, .3):
    y = rng.random(60000) < w; x = np.where(y, rng.normal(2.5, 1, len(y)), rng.normal(0, 1, len(y)))
    b, _ = RU.gmm2(x); assert abs(b['pi'][1] - w) < .02, b
    bt, _ = RU.gmm2(x, tied=True); assert abs(bt['pi'][1] - w) < .02, bt
x = rng.normal(size=60000); assert abs((x > RU.otsu_threshold(x)).mean() - .5) < .05
assert RU.valley_threshold(x) is None
y = rng.random(60000) < .3; xb = np.where(y, rng.normal(4, 1, len(y)), rng.normal(0, 1, len(y)))
assert abs(RU.valley_threshold(xb) - 2.2) < .5
# 2. Youden threshold against true labels is prevalence-invariant (density crossing, 1.25 for N(0,1) vs N(2.5,1))
for w in (.05, .2, .5):
    y = rng.random(200000) < w; x = np.where(y, rng.normal(2.5, 1, len(y)), rng.normal(0, 1, len(y)))
    t, _ = RU.youden_threshold(x, y.astype(float)); assert abs(t - 1.25) < .15, (w, t)
# 3. GAP count equals the C10 gap_counts definition on random answers
off = np.r_[0, np.cumsum(rng.integers(1, 30, 300))]; z = RU.answer_z(rng.normal(size=off[-1]), off)
def gap_counts(z, off):
    k = []
    for a, b in zip(off[:-1], off[1:]):
        m = b - a
        if m == 1: k.append(1); continue
        zz = np.sort(z[a:b])[::-1]; km = min(int(np.ceil(m / 2)), m - 1)
        k.append(int(np.argmax(zz[:km] - zz[1:km + 1]) + 1))
    return np.array(k)
assert np.array_equal(RU.gap_k(z, off)[0], gap_counts(z, off))
# 4. gap null: on Gaussian data the alpha=.1 rule flags ~10% of answers
crit = RU.gap_null(rng.normal(size=50000), np.diff(off), (.1,), seed=1)
k, _ = RU.gap_k(z, off, crit=crit[.1]); frac = (k[np.diff(off) > 1] > 0).mean(); assert .05 < frac < .16, frac
print('PASS')
