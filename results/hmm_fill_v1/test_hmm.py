"""Synthetic check: EM recovers (pi, a, b) of a known chain; the HMM posterior with a = b = prevalence equals the
independent naive-Bayes posterior."""
import numpy as np
import hmm as H
rng = np.random.default_rng(0)
A_, pi, a, b = 4000, .2, .45, .12
n = rng.integers(3, 25, A_); off = np.r_[0, np.cumsum(n)]
s = np.zeros(off[-1], int)
for j in range(A_):
    s[off[j]] = rng.random() < pi
    for t in range(off[j] + 1, off[j + 1]):
        s[t] = rng.random() < (a if s[t - 1] else b)
psi = np.array([.7, .6, .8, .55, .65]); eta = np.array([.8, .85, .7, .9, .75])
V = np.where(s[:, None] == 1, np.where(rng.random((len(s), 5)) < psi, 1, -1), np.where(rng.random((len(s), 5)) < eta, -1, 1))
le1, le0 = H.log_emissions(V, psi, eta)
q, d = H.em(le1, le0, off, start=s.mean())
print('EM', {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}, 'true', pi, a, b)
assert abs(d['a'] - a) < .03 and abs(d['b'] - b) < .02 and d['loglik_monotone']
p0 = s.mean(); qi, _, _, _ = H.forward_backward(le1, le0, off, p0, p0, p0)
nb = 1 / (1 + np.exp(-(np.log(p0 / (1 - p0)) + le1 - le0)))
assert np.abs(qi - nb).max() < 1e-9, np.abs(qi - nb).max()
print('independent-chain posterior equals naive Bayes: max diff', float(np.abs(qi - nb).max()))
print('PASS')
