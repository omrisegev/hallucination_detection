"""Stage 3 (rigorous recipe): moment estimates of a 2-state Markov chain over the steps of an answer.

Model. Inside an answer the error indicator y_t is a chain with a = P(err | prev err), b = P(err | prev ok),
lambda = a - b. Group votes (or group scores) are conditionally independent given y_t, across groups AND steps.
Then, for centered columns x_t and the rank-one cross-group factor u (u u^T = off-diagonal of C_0):
    C_L = E[x_t x_{t+L}^T] = lambda^L u u^T                                   (stationary chain)
so every lag matrix is rank one with the SAME u, and rho_L := <C_L, u u^T> / <u u^T, u u^T> = lambda^L.

Artifact. GAP's per-answer quota and per-answer z make the votes of one answer exchangeably dependent (a
symmetric function of the answer's multiset of values). A within-answer permutation of the step order keeps that
dependence and destroys the chain. Its expectation is exact, no Monte Carlo: for an answer of length n the
expected lag-L cross product under a uniform permutation is the all-pairs mean M_a = (s s^T - sum x x^T)/(n(n-1)).
    C_L^perm = sum_a (n_a - L)+ M_a / sum_a (n_a - L)+.
The permutation also removes the chain's own exchangeable part (the answer-level clustering a chain creates):
    E[rho_L - rho_L^perm] = lambda^L - mbar_L(lambda),
    mbar_L(lambda) = sum_a (n_a-L)+ m_a(lambda) / sum_a (n_a-L)+,  m_a(lambda) = 2/(n(n-1)) sum_d (n-d) lambda^d.
The corrected estimator solves lambda - mbar_1(lambda) = rho_1 - rho_1^perm on the increasing branch.
Stationarity (pi_t constant) is assumed in both estimators; it is a declared approximation.

Everything reduces to the scalar projection z_t = u^T x_t, because <x x'^T, u u^T> = (u^T x)(u^T x').
The off-diagonal-only variant subtracts sum_k u_k^2 x_k x'_k (same group, different steps excluded).
Labels are never used in this module.
"""
import numpy as np
from scipy.optimize import brentq


def positions(off):
    n = np.diff(off)
    return np.arange(off[-1]) - np.repeat(off[:-1], n), n


def per_answer_lag(x, off, u, L, offdiag=False):
    """Per-answer sums of the lag-L projection and the number of lag-L pairs. x: centered (N, K)."""
    pos, n = positions(off)
    z = x @ u
    i = np.flatnonzero(pos < np.repeat(n, n) - L); j = i + L
    prod = z[i] * z[j]
    if offdiag:
        prod = prod - ((x[i] * x[j]) @ (u * u))
    aid = np.repeat(np.arange(len(n)), n)[i]
    S = np.bincount(aid, prod, len(n))
    cnt = np.maximum(n - L, 0).astype(float)
    return S, cnt


def per_answer_perm(x, off, u, L, offdiag=False):
    """Per-answer expected lag-L sum under a uniform within-answer permutation: (n-L)+ <M_a, u u^T>."""
    pos, n = positions(off)
    z = x @ u
    na = len(n); aid = np.repeat(np.arange(na), n)
    sz = np.bincount(aid, z, na); sz2 = np.bincount(aid, z * z, na)
    pair = sz * sz - sz2                                       # sum over ordered pairs i != j of z_i z_j
    if offdiag:
        u2 = u * u
        sx = np.column_stack([np.bincount(aid, x[:, k], na) for k in range(x.shape[1])])
        sx2 = np.column_stack([np.bincount(aid, x[:, k] ** 2, na) for k in range(x.shape[1])])
        pair = pair - ((sx * sx - sx2) @ u2)
    m = np.where(n >= 2, pair / np.maximum(n * (n - 1), 1), 0.)
    cnt = np.maximum(n - L, 0).astype(float)
    return cnt * m, cnt


def rho(x, off, u, L, offdiag=False, perm=False, w=None):
    """<C_L, u u^T> / <u u^T, u u^T> (offdiag: both inner products over off-diagonal entries). w: answer weights,
    shape (na,) or (B, na) for a bootstrap."""
    S, cnt = (per_answer_perm if perm else per_answer_lag)(x, off, u, L, offdiag)
    RR = (u @ u) ** 2 - (float((u ** 4).sum()) if offdiag else 0.)
    if w is None:
        return float(S.sum() / cnt.sum() / RR)
    return (w @ S) / (w @ cnt) / RR


def lag_matrix(x, off, L):
    pos, n = positions(off)
    i = np.flatnonzero(pos < np.repeat(n, n) - L); j = i + L
    Cm = x[i].T @ x[j] / len(i)
    return (Cm + Cm.T) / 2


def mbar(lam, n, L):
    """Length-weighted all-pairs mean of lam^|i-j| (the chain's exchangeable part seen by the permutation null)."""
    n = np.asarray(n); wts = np.maximum(n - L, 0).astype(float); keep = (n >= 2) & (wts > 0)
    n, wts = n[keep], wts[keep]
    ns, inv = np.unique(n, return_inverse=True)
    ma = np.empty(len(ns))
    for t, m in enumerate(ns):
        d = np.arange(1, m)
        ma[t] = 2. / (m * (m - 1)) * ((m - d) * lam ** d).sum()
    return float((wts * ma[inv]).sum() / wts.sum())


def corrected_lambda(r1_minus_perm, n):
    """Solve lam - mbar_1(lam) = target on the increasing branch [lo, lam*]; clipped to the branch ends."""
    f = lambda l: l - mbar(l, n, 1)
    grid = np.linspace(-.95, .995, 400); fv = np.array([f(g) for g in grid])
    top = int(np.argmax(fv)); lo = 0
    tgt = float(r1_minus_perm)
    if tgt >= fv[top]:
        return float(grid[top]), True
    if tgt <= fv[lo]:
        return float(grid[lo]), True
    k = int(np.flatnonzero(fv[:top + 1] >= tgt)[0])
    return float(brentq(lambda l: f(l) - tgt, grid[max(k - 1, 0)], grid[k])), False


def predicted_corrected(lam, n, L):
    return lam ** L - mbar(lam, n, L)


def first_step_prevalence(V, off, delta, eta):
    """pi_1 from the mean group vote at the first step: E[v | t=1] = (1 - 2 eta) + 2 delta pi_1."""
    mu1 = V[off[:-1]].mean(0); D = 2 * np.asarray(delta)
    return float(np.clip(((mu1 - (1 - 2 * np.asarray(eta))) * D).sum() / (D @ D), 0, 1))


def chain_from_moments(lam, pibar, pi1, n):
    """Length equation: pibar = pi_inf (1 - g) + pi1 g, g = mean over steps of lam^(t-1); then b = pi_inf (1 - lam),
    a = b + lam. Returns (a, b, pi_inf, clipped)."""
    n = np.asarray(n)
    g = float(sum(((lam ** np.arange(m)).sum()) for m in n) / n.sum()) if lam != 0 else float(len(n) / n.sum())
    pinf = (pibar - pi1 * g) / (1 - g) if g < 1 else pibar
    clipped = not (0 < pinf < 1)
    pinf = float(np.clip(pinf, 1e-3, 1 - 1e-3))
    b = pinf * (1 - lam); a = b + lam
    if not (0 <= b <= 1 and 0 <= a <= 1):
        clipped = True
        b = float(np.clip(b, 1e-3, 1 - 1e-3)); a = float(np.clip(a, 1e-3, 1 - 1e-3))
    return float(a), float(b), pinf, clipped


def design_effect(C0, u, w):
    """Variance inflation of the naive-Bayes log-likelihood ratio sum_k w_k v_k under the residual (within-class)
    covariance W = C0 - u u^T, relative to independent groups: DEFF = w^T W w / w^T diag(W) w. tau = 1 / DEFF is
    the evidence share of K_eff = K / DEFF effectively independent groups (Kish)."""
    Wr = C0 - np.outer(u, u)
    return float((w @ Wr @ w) / (w @ np.diag(np.diag(Wr)) @ w))
