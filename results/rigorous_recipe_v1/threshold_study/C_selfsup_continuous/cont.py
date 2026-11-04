"""Part 2: a continuous count anchored to C10's error class.  python cont.py [bench prm] -> cont.json, cont.log

All variants start from C10's binary posterior P (GAP votes -> groups -> spectral cross fit) and use it as SOFT
pseudo-labels; nothing is fitted from a free start, so the latent class cannot switch to another structure the way
the free-start mixtures M0-M2 (stage2_posterior) did. Count k_a = round(sum of the new posterior), min 0; flags =
top-k by C10's ranking r unless marked 'p' (top-k by the new posterior). Labels only in cc.evaluate / pooled AUC.

  K1     one EM step: per group k, Gaussian class-conditionals of the continuous group score XG_k with weights P and
         1-P (unequal variances); posterior = naive Bayes over groups with C10's prior pi. Not iterated.
  K1em   K1 iterated to convergence (pi updated): the drift control. Shows where a free EM goes from C10's start.
  K2     1-D calibration of C10's continuous ranking r: soft-target logistic  P ~ sigmoid(a + b r). With an intercept
         the fitted mean equals mean(P) exactly, so the prevalence is C10's by construction; only the split of the
         expected count across steps/answers changes.
  K2g    1-D Gaussian class-conditionals of r (weights P, 1-P, unequal variances) and C10's pi; not mean-preserving.
  K3     K2 plus the globally standardized raw PRM probability (column 1) as a second input, the only input that
         carries the answer-level error rate (all others are per-answer z).
  K4     K3 plus the answer mean of column 1 (answer-level PRM error level) as a third input.
Movement from C10 is reported as corr(P, P_new), mean |P - P_new| and the prevalence change.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cc  # noqa: E402

M, W = cc.M, cc.W


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9); return np.log(p / (1 - p))


def gauss_llr(Z, P):
    """Per-column log N(z|mu1,s1) - log N(z|mu0,s0), weights P / 1-P."""
    L = np.zeros(Z.shape[0])
    for k in range(Z.shape[1]):
        z = Z[:, k]; m1 = np.average(z, weights=P); m0 = np.average(z, weights=1 - P)
        s1 = np.sqrt(np.average((z - m1) ** 2, weights=P)); s0 = np.sqrt(np.average((z - m0) ** 2, weights=1 - P))
        L += norm.logpdf(z, m1, s1) - norm.logpdf(z, m0, s0)
    return L


def soft_logistic(F, P, iters=100, l2=1e-6):
    A = np.column_stack([np.ones(len(P)), F]); b = np.zeros(A.shape[1]); b[0] = logit(P.mean())
    for _ in range(iters):
        q = sig(A @ b); g = A.T @ (q - P) / len(P) + l2 * np.r_[0, b[1:]]
        H = (A * (q * (1 - q))[:, None]).T @ A / len(P) + l2 * np.eye(len(b))
        st = np.linalg.solve(H, g); b -= st
        if np.abs(st).max() < 1e-10:
            break
    return sig(A @ b), b


def pooled_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run(d):
    c, off, keep = d['c'], d['off'], d['keep']
    err = c.err.astype(bool); ev = keep & np.repeat(d['ans_eval'], np.diff(off))
    XG, VG = cc.group_matrix(d); f = d['f10']
    assert np.array_equal(VG, f['VG'])
    sp = M.spectral_binary(VG, anchor=f['ag'])
    r = XG @ W.lw(sp['psi'], sp['eta']); assert np.allclose(r, f['rank'])
    P, pi = f['P'], f['pi']
    post = {'C10': P}
    post['K1'] = sig(logit(pi) + gauss_llr(XG, P))
    Q, p_ = P.copy(), pi; it = 0
    for it in range(300):
        Qn = sig(logit(p_) + gauss_llr(XG, Q)); p_ = float(Qn.mean())
        if np.abs(Qn - Q).max() < 1e-7:
            Q = Qn; break
        Q = Qn
    post['K1em'] = Q
    post['K2'], b2 = soft_logistic(r[:, None], P)
    z = r; m1, m0 = np.average(z, weights=P), np.average(z, weights=1 - P)
    s1, s0 = np.sqrt(np.average((z - m1) ** 2, weights=P)), np.sqrt(np.average((z - m0) ** 2, weights=1 - P))
    post['K2g'] = sig(logit(pi) + norm.logpdf(z, m1, s1) - norm.logpdf(z, m0, s0))
    post['K3'], b3 = soft_logistic(np.column_stack([r, d['X'][:, 1]]), P)
    am = np.repeat(np.add.reduceat(d['X'][:, 1], off[:-1]) / np.diff(off), np.diff(off))
    post['K4'], b4 = soft_logistic(np.column_stack([r, d['X'][:, 1], am]), P)
    out = {}
    for name, Pn in post.items():
        k = np.add.reduceat(Pn, off[:-1])
        o = cc.evaluate(d, r, k, P=Pn)
        o.update(pooled_post_auc=pooled_auc(err[ev], Pn[ev]), corr_with_C10P=float(np.corrcoef(Pn, P)[0, 1]),
                 mean_abs_move=float(np.abs(Pn - P).mean()), sum_flags=int(np.rint(k).clip(0).sum()))
        out[name] = o
        if name in ('K1', 'K1em'):
            out[name + 'p'] = cc.evaluate(d, Pn + 1e-9 * r, k, P=Pn)
            out[name + 'p'].update({kk: o[kk] for kk in ('pooled_post_auc', 'corr_with_C10P', 'mean_abs_move', 'sum_flags')})
    out['K1em']['iters'] = it + 1; out['K2']['coef'] = b2.tolist(); out['K3']['coef'] = b3.tolist(); out['K4']['coef'] = b4.tolist()
    out['_c10_pi'] = pi
    for a in list(out):
        if a.startswith('_'):
            continue
        if a != 'C10':
            out[a]['minus_C10'] = cc.boot_vs(d, out[a]['_st'], out['C10']['_st'])
    for a in out:
        if not a.startswith('_'):
            out[a].pop('_st')
    out['_truth'] = cc.label_truth(d)
    tk = np.add.reduceat((err & keep).astype(int), off[:-1])
    out['_truth']['true_errors_eval'] = int(tk[d['ans_eval']].sum())
    return out


def main():
    cells = cc.CELLS if len(sys.argv) == 1 else [tuple(sys.argv[1:3])]
    res = {}
    for b, p, *_ in cells:
        d = pickle.load(open(HERE / 'cache' / f'{b}_{p}.pkl', 'rb'))
        r = res[f'{b}_{p}'] = run(d)
        print(f'{b}_{p}', 'truth', r['_truth'], 'C10 pi', round(r['_c10_pi'], 3), flush=True)
        for a, o in r.items():
            if a.startswith('_'):
                continue
            print(f"  {a:6s} PRMS {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} postwAUC {o['post_within_auc']:.3f} pooledAUC {o['pooled_post_auc']:.3f}"
                  f" prev {o['est_prev']:.3f} fl/err {o['flags_over_errors']:.2f} mae {o['mae_k']:.2f} rho_k {o['rho_k']:.3f} zero {o['zero_flag']:.3f}"
                  f" corrP {o['corr_with_C10P']:.3f} move {o['mean_abs_move']:.3f}"
                  + (f"  d {o['minus_C10']['delta']:+.2f}{np.round(o['minus_C10']['ci'], 2)}" if 'minus_C10' in o else ''), flush=True)
    if len(sys.argv) == 1:
        (HERE / 'cont.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
