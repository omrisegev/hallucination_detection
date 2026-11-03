"""2-state HMM over the steps of each answer, with fixed per-step emissions and label-free EM on (pi, a, b).

Steps of answer j are off[j]:off[j+1]. State 1 = error. a = P(1 | previous 1), b = P(1 | previous 0), pi = P(1 at step 0).
All answers are processed together, padded to the longest answer.
"""
import numpy as np


def _pad(off):
    n = np.diff(off); L = int(n.max())
    idx = off[:-1, None] + np.arange(L)[None, :]
    return idx, np.arange(L)[None, :] < n[:, None], n


def forward_backward(le1, le0, off, pi, a, b):
    """le1/le0: per-step log P(obs | error) / log P(obs | correct). Returns (q per step, expected transition counts, loglik)."""
    idx, msk, n = _pad(off); A, L = idx.shape
    m = np.maximum(le1, le0); l1 = np.exp(le1 - m); l0 = np.exp(le0 - m)
    E1 = np.where(msk, l1[np.minimum(idx, len(l1) - 1)], 1.); E0 = np.where(msk, l0[np.minimum(idx, len(l0) - 1)], 1.)
    T = np.array([[1 - b, b], [1 - a, a]])                       # T[i, j] = P(j | previous i)
    al = np.zeros((A, L, 2)); cs = np.ones((A, L))
    x = np.column_stack([(1 - pi) * E0[:, 0], pi * E1[:, 0]]); cs[:, 0] = x.sum(1); al[:, 0] = x / cs[:, :1]
    for t in range(1, L):
        pr = al[:, t - 1] @ T
        x = pr * np.column_stack([E0[:, t], E1[:, t]]); s = x.sum(1)
        act = msk[:, t]; cs[act, t] = s[act]
        al[:, t] = np.where(act[:, None], x / np.where(s > 0, s, 1)[:, None], al[:, t - 1])
    be = np.ones((A, L, 2))
    for t in range(L - 2, -1, -1):
        act = msk[:, t + 1]
        y = (np.column_stack([E0[:, t + 1], E1[:, t + 1]]) * be[:, t + 1]) @ T.T
        be[:, t] = np.where(act[:, None], y / np.where(act, cs[:, t + 1], 1)[:, None], 1.)
    g = al * be; g /= g.sum(2, keepdims=True)
    q = np.zeros(len(le1)); q[idx[msk]] = g[..., 1][msk]
    xi = np.zeros((2, 2))
    for t in range(1, L):
        act = msk[:, t]
        if not act.any():
            break
        e = np.column_stack([E0[act, t], E1[act, t]]) * be[act, t]
        z = al[act, t - 1][:, :, None] * T[None] * e[:, None, :]
        xi += (z / z.sum((1, 2), keepdims=True)).sum(0)
    ll = float(np.log(cs[msk]).sum() + m.sum())
    return q, xi, g[:, 0, 1], ll


def em(le1, le0, off, start, tol=1e-6, max_iter=500):
    pi = a = b = float(start); hist = []
    for it in range(max_iter):
        q, xi, q0, ll = forward_backward(le1, le0, off, pi, a, b)
        npi = float(q0.mean()); na = float(xi[1, 1] / xi[1].sum()); nb = float(xi[0, 1] / xi[0].sum())
        hist.append(ll)
        if max(abs(npi - pi), abs(na - a), abs(nb - b)) < tol:
            pi, a, b = npi, na, nb; break
        pi, a, b = npi, na, nb
    q, _, _, ll = forward_backward(le1, le0, off, pi, a, b)
    return q, dict(pi=pi, a=a, b=b, iters=it + 1, loglik=ll, loglik_monotone=bool(np.all(np.diff(hist) > -1e-6)))


def log_emissions(V, psi, eta):
    psi, eta = np.clip(psi, 1e-4, 1 - 1e-4), np.clip(eta, 1e-4, 1 - 1e-4); P = V > 0
    le1 = np.where(P, np.log(psi), np.log(1 - psi)).sum(1); le0 = np.where(P, np.log(1 - eta), np.log(eta)).sum(1)
    return le1, le0
