"""Stage 2 models: one posterior for ranking and count, on the continuous L-SML group scores xi (n x K).

All models are two-class latent models, y = 1 an error step, fitted by EM without labels on one cell.
  M0  xi | y ~ N(mu_y, Psi), Psi diagonal and shared: groups conditionally independent given y (Jaffe 2016 cross stage).
  M1  xi | y ~ N(mu_y, lam lam^T + Psi): adds ONE continuous common factor f ~ N(0,1) shared by all groups
      (xi = mu_y + lam f + eps). This is the dependence that made the binary estimate follow the threshold.
  M2  M1 with an answer-level prevalence: y_n ~ Bern(pi_a) inside answer a, pi_a ~ Beta(kappa*pi, kappa*(1-pi))
      (empirical Bayes; kappa by the method of moments on the answers' posterior means).
Label orientation: the error class is the one with the higher mean on the anchor (PRM) group.
"""
import numpy as np


def _logpdf_full(X, mu, S):
    L = np.linalg.cholesky(S)
    Z = np.linalg.solve(L, (X - mu).T)
    return -.5 * (Z * Z).sum(0) - np.log(np.diag(L)).sum() - .5 * X.shape[1] * np.log(2 * np.pi)


def _fa1(S, iters=200):
    """One-factor analysis of a covariance S: S ~ lam lam^T + diag(psi)."""
    w, V = np.linalg.eigh(S)
    lam = V[:, -1] * np.sqrt(max(w[-1] - np.median(w), 1e-6))
    psi = np.clip(np.diag(S) - lam ** 2, 1e-4, None)
    for _ in range(iters):
        b = lam / psi; c = 1. / (1. + lam @ b)               # posterior of f: E[f|x] = c b^T x, Var = c
        Sb = S @ b
        Eff = c + c * c * (b @ Sb)                            # E[f^2] averaged
        lam_new = c * Sb / Eff
        psi = np.clip(np.diag(S) - lam_new * (c * Sb), 1e-4, None)
        if np.abs(lam_new - lam).max() < 1e-8:
            lam = lam_new; break
        lam = lam_new
    return lam, psi


def fit(X, anchor, off=None, model='M0', iters=500, tol=1e-7, init=None):
    """Returns dict(post, prev, mu, cov, loglik, n_params, pi_a, kappa, iters)."""
    X = np.asarray(X, float); n, K = X.shape
    q = np.clip(init, .02, .98) if init is not None else (X[:, anchor] > np.quantile(X[:, anchor], .8)).astype(float) * .8 + .1
    na = None if off is None else len(off) - 1
    aid = None if off is None else np.repeat(np.arange(na), np.diff(off))
    pi_a, kappa, ll_old = None, None, -np.inf
    for it in range(iters):
        # M-step
        w1, w0 = q, 1 - q
        pi = float(q.mean())
        mu1 = w1 @ X / w1.sum(); mu0 = w0 @ X / w0.sum()
        S = ((w1[:, None] * (X - mu1)).T @ (X - mu1) + (w0[:, None] * (X - mu0)).T @ (X - mu0)) / n
        if model == 'M0':
            cov = np.diag(np.diag(S))
        else:
            lam, psi = _fa1(S); cov = np.outer(lam, lam) + np.diag(psi)
        if model == 'M2':
            m_a = np.bincount(aid, q, na) / np.diff(off); n_a = np.diff(off)
            vb = np.var(m_a) - np.mean(pi * (1 - pi) / n_a)
            kappa = float(np.clip(pi * (1 - pi) / max(vb, 1e-6) - 1, .5, 1e4))
            pi_a = (n_a * m_a + kappa * pi) / (n_a + kappa)
            prior = np.clip(pi_a[aid], 1e-4, 1 - 1e-4)
        else:
            prior = np.full(n, pi)
        # E-step
        l1 = _logpdf_full(X, mu1, cov) + np.log(prior); l0 = _logpdf_full(X, mu0, cov) + np.log(1 - prior)
        mx = np.maximum(l1, l0); ll = float(np.sum(mx + np.log(np.exp(l1 - mx) + np.exp(l0 - mx))))
        q = 1 / (1 + np.exp(l0 - l1))
        if abs(ll - ll_old) < tol * abs(ll):
            break
        ll_old = ll
    if mu1[anchor] < mu0[anchor]:                                # label switch
        q = 1 - q; mu0, mu1 = mu1, mu0
        if pi_a is not None:
            pi_a = 1 - pi_a
    k_cov = K if model == 'M0' else 2 * K
    n_params = 2 * K + k_cov + 1 + (1 if model == 'M2' else 0)
    return dict(post=q, prev=float(q.mean()), mu=(mu0, mu1), cov=cov, loglik=ll, n_params=n_params,
                bic=float(-2 * ll + n_params * np.log(n)), pi_a=pi_a, kappa=kappa, iters=it + 1)


def fit_best(X, anchor, off=None, model='M0', qs=(.5, .7, .8, .9, .95)):
    """EM from several label-free starts (top (1-q) of the anchor group flagged); keep the highest likelihood.
    Needed because a common factor nearly parallel to the class direction is only weakly identified (it is told
    apart from the class only through non-Gaussian, bimodal structure), so EM has local optima."""
    best, starts = None, []
    for q in qs:
        init = (X[:, anchor] > np.quantile(X[:, anchor], q)).astype(float) * .8 + .1
        r = fit(X, anchor, off=off, model=model, init=init); starts.append((q, r['prev'], r['loglik']))
        if best is None or r['loglik'] > best['loglik']:
            best = r
    best['starts'] = starts
    return best
