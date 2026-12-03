"""Small helpers: clustered-bootstrap AUROC (tie-aware), grid evaluation of a ranking gate, curve summaries."""
import numpy as np

from common import RA, L


def boot_auroc(y, s, gi, W):
    """AUROC with mid-ties for every bootstrap draw (row 0 = point). W: (D, G) group draw counts, gi: group of each row."""
    y = np.asarray(y, bool); u, inv = np.unique(np.asarray(s, float), return_inverse=True); U = len(u)
    out = np.zeros(len(W))
    for d in range(len(W)):
        w = W[d, gi]
        w1 = np.bincount(inv[y], w[y], U); w0 = np.bincount(inv[~y], w[~y], U)
        c0 = np.cumsum(w0) - w0                                  # clean weight strictly below each value
        den = w1.sum() * w0.sum()
        out[d] = np.nan if den == 0 else float((w1 * (c0 + .5 * w0)).sum() / den)
    return out


def auc_ci(y, s, gi, W):
    a = boot_auroc(y, s, gi, W)
    return dict(auroc=float(a[0]), ci=L.ci(a), n=int(len(y)), n_pos=int(np.sum(y)))


def grid_eval(C, f0, score, shares, Wd, gi):
    """For each share: open the top round(share*N) answers by score, GAP flags only there. Returns dict share -> metrics
    (with '_boot')."""
    out = {}
    for sh in shares:
        op = RA.gate_open(score, sh)
        out[sh] = RA.score_flags(C, f0 & L.expand(op, C.off), Wd, gi)
        out[sh]['open_n'] = int(op.sum())
        if C.bench == 'processbench':
            out[sh]['wrong_opened'] = float(op[C.y_ans].mean()); out[sh]['clean_closed'] = float((~op)[~C.y_ans].mean())
        else:
            out[sh]['wrong_opened'] = float(op[C.y_ans].mean())
    return out


def summarize_curve(curve, key, grid, pi, tol=1.5):
    """argmax / max on the .01 grid (+ pi), tolerance intervals on the .01 grid, pi +/- .15 comparison."""
    pts = sorted(curve)
    vals = {sh: curve[sh][key] for sh in pts}
    best = max(pts, key=lambda sh: vals[sh]); vmax = vals[best]; vpi = vals[pi]
    g = [sh for sh in grid]
    def interval(th):
        ok = [sh for sh in g if vals[sh] >= th]
        if not ok: return None
        contiguous = all(vals[sh] >= th for sh in g if min(ok) <= sh <= max(ok))
        return dict(lo=min(ok), hi=max(ok), contiguous=bool(contiguous), n_points=len(ok))
    return dict(argmax_share=best, max=vmax, at_pi=vpi, within_max_minus_tol=interval(vmax - tol),
                within_pi_minus_tol=interval(vpi - tol))


def diff_ci(a, b, key):
    d = a['_boot'][key] - b['_boot'][key]
    return dict(delta=float(d[0]), ci=L.ci(d))


def pt_ci(a, key):
    v = a['_boot'][key]
    return dict(value=float(v[0]), ci=L.ci(v))
