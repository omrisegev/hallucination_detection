"""Label-free step-level transforms of chosen_surprisal (cs), realized_z (rz), realized_drv (rd).
Every transform uses only the step table of the pool being scored (per-answer or pool-level unlabeled statistics)."""
import numpy as np
from common import L, SD


def az(x, off):
    return L.answer_z_masked(np.asarray(x, float), off, np.isfinite(x))


def base(P):
    raw = SD.readout(P)
    return dict(cs=raw[:, 2].copy(), rz=raw[:, 11].copy(), rd=raw[:, 12].copy())


def pos_bucket(P, cap=9):
    return np.minimum(P.pos, cap)


def pos_center(x, P, cap=9, stat='median', scale=False, maxpos=None):
    """Answer-z, then subtract the pool's per-position location (median of answer-z over ALL steps at that position)."""
    z = az(x, P.off); b = pos_bucket(P, cap); out = z.copy()
    for j in np.unique(b):
        if maxpos is not None and j > maxpos: continue
        m = b == j
        loc = np.median(z[m]) if stat == 'median' else z[m].mean()
        out[m] = z[m] - loc
        if scale:
            q = np.quantile(z[m], [.25, .75]); sd = (q[1] - q[0]) / 1.349
            out[m] /= max(sd, 1e-3)
    return out


def relpos_center(x, P, nb=10):
    z = az(x, P.off); n = np.repeat(np.diff(P.off), np.diff(P.off)); r = np.where(n > 1, P.pos / np.maximum(n - 1, 1), 0.)
    b = np.minimum((r * nb).astype(int), nb - 1); out = z.copy()
    for j in np.unique(b):
        m = b == j; out[m] = z[m] - np.median(z[m])
    return out


def pos_len_center(x, P, cap=9, nl=3):
    """Pool median of answer-z per (position x log-length tercile) cell."""
    z = az(x, P.off); ln = np.log(np.maximum(P.ntok, 1)); e = np.quantile(ln, np.linspace(0, 1, nl + 1)[1:-1])
    b = pos_bucket(P, cap) * 10 + np.digitize(ln, e); out = z.copy()
    for j in np.unique(b):
        m = b == j; out[m] = z[m] - np.median(z[m])
    return out


def onset(x, P):
    """Causal innovation: answer-z minus the mean of the preceding steps' answer-z (0 at step 0)."""
    z = az(x, P.off); out = np.zeros_like(z)
    for a, b in zip(P.off[:-1], P.off[1:]):
        v = z[a:b]; c = np.cumsum(v); prev = np.r_[0, c[:-1]] / np.maximum(np.arange(b - a), 1)
        out[a:b] = np.where(np.arange(b - a) > 0, v - prev, 0.)
    return out


def rz_rec(P, center=False, per_token=False):
    """Reconstruct the pooled excess-surprisal z from step means (top-15 entropy proxy for the top-50 entropy).
    center: subtract the answer's pooled mean excess per token (answer-local null)."""
    n = np.maximum(P.ntok, 1).astype(float); ms, mH, mVE = P.hard[:, 2, 1], P.hard[:, 0, 1], P.hard[:, 1, 1]
    ex = n * (ms - mH); den = np.sqrt(n * (mVE + .01))
    if center:
        a = np.repeat(np.arange(P.n), np.diff(P.off)); ok = np.isfinite(ex)
        S = np.bincount(a[ok], ex[ok], P.n); N = np.bincount(a[ok], n[ok], P.n); ex = ex - n * (S / np.maximum(N, 1))[a]
    z = ex / den if not per_token else (ex / n) / np.sqrt(mVE + .01)
    if P.bench == 'prmbench' and not P.nonempty.all():
        z = L.fill_empty_answer_mean(np.where(P.nonempty, z, np.nan)[:, None], P.off, P.nonempty)[:, 0]
    return z


def pos_center_raw(x, P, cap=9, maxpos=None):
    """Subtract the pool median of the RAW value per position (no answer-z). Stratified AUC is unchanged by design."""
    x = np.asarray(x, float); b = pos_bucket(P, cap); out = x.copy()
    for j in np.unique(b):
        if maxpos is not None and j > maxpos: continue
        m = b == j; out[m] = x[m] - np.nanmedian(x[m])
    return out


def resid_on(x, ref, P):
    """Answer-z both, then remove the pool OLS projection of x on ref (label-free orthogonalization)."""
    zx, zr = az(x, P.off), az(ref, P.off); beta = (zx @ zr) / max(zr @ zr, 1e-12)
    return zx - beta * zr, beta


def exceed_count(P, c=2, q=.9):
    """Number of tokens of the step above the answer's pooled q-quantile of token values (from the stored top-48 values;
    exact when the answer's top (1-q) tokens are all inside the per-step top-48 lists)."""
    out = np.zeros(P.off[-1])
    for a, b in zip(P.off[:-1], P.off[1:]):
        T_ = P.top[a:b, c, :].astype(float); n = P.ntok[a:b].astype(float); tot = n.sum()
        k = max(int(np.ceil((1 - q) * tot)), 1); v = np.sort(T_[np.isfinite(T_)])[::-1]
        thr = v[min(k, len(v)) - 1] if len(v) else np.inf
        out[a:b] = np.sum(np.where(np.isfinite(T_), T_ >= thr, False), 1)
    return np.log1p(out)


def pos_table(x, P, cap=9):
    z = az(x, P.off); b = pos_bucket(P, cap)
    return {int(j): float(np.median(z[b == j])) for j in np.unique(b)}


def pos_center_table(x, P, table, cap=9):
    z = az(x, P.off); b = pos_bucket(P, cap)
    return z - np.array([table.get(int(j), 0.) for j in b])
