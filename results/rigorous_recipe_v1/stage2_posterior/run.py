"""Stage 2, one posterior (plan: docs/experiments/RIGOROUS_RECIPE_PLAN_2026-11-04_HE.md). Representation = R1.

R1      stage-1 carry: L-SML ranking s, GAP/raw votes, unweighted group vote, spectral count, top-k by s.
V       R1 with the group vote replaced by within-group binary SML (Jaffe 2016's binary virtual classifier: the
        group's own spectral_binary fit, posterior > .5). Groups of <= 2 keep the unweighted vote (not identifiable).
M0/M1/M2  two-class EM on the continuous L-SML group scores xi (rr_mixture): conditionally independent groups /
        + one common factor / + an answer-level Beta prevalence. Count k = max(1, round(sum posterior)).
        Suffix _s: top-k by the L-SML score s; suffix _p: top-k by the model posterior (one model for both).
TENSOR  label-free check only: third-moment prevalence of xi (Jaffe 2015 formula, which holds for continuous
        conditionally independent views).
python run.py [prm ...] -> RESULTS.json, run.log
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rr_common as C  # noqa: E402
import rr_mixture as MX  # noqa: E402
E, S8, M, SC = C.E, C.S8, C.M, C.SC


def sml_group_votes(V, g):
    groups = np.unique(g[g >= 0]); cols, info = [], {}
    for k in groups:
        Vk = V[:, g == k]
        if Vk.shape[1] >= 3:
            sp = M.spectral_binary(Vk, anchor=0)
            p = SC.posterior(Vk, sp['psi'], sp['eta'], float(np.clip(sp['prevalence'], .01, .99)))
            cols.append(np.where(p > .5, 1., -1.)); info[int(k)] = dict(size=int(Vk.shape[1]), prev=float(sp['prevalence']))
        else:
            cols.append(np.where(Vk.mean(1) > 0, 1., -1.)); info[int(k)] = dict(size=int(Vk.shape[1]), rule='mean>0')
    return np.column_stack(cols), int(np.flatnonzero(groups == g[0])[0]), info


def kflags(cell, post, rank):
    k = np.maximum(1, np.rint(np.add.reduceat(post, cell.off[:-1]))).astype(int)
    return E.topk_flags(rank, cell.off, k)


def run(prm):
    cell = C.Cell(prm); c = cell.c; off = cell.off
    s_auto, _ = S8.auto(cell.Z, cell.zp)
    F, score, post, diag = {'AUTO+GAP': S8.gap_flags(c, s_auto)}, {'AUTO+GAP': s_auto}, {}, {}
    # R0 recipe (reference)
    X0 = np.column_stack([cell.zp, (cell.rawp - cell.rawp.mean()) / cell.rawp.std(), cell.Z])
    s0, g0, _ = C.lsml(X0, X0[:, 0]); V0 = C.votes(cell, X0, s0, {1: cell.rawp > .5})
    VG0, _, a0 = C.group_votes(V0, g0); F['R0'], post['R0'], _ = C.spectral_count(cell, VG0, a0, s0); score['R0'] = s0
    # R1 carry
    X, absolute = C.build_R1(cell)
    s, g, d = C.lsml(X, X[:, 0]); V = C.votes(cell, X, s, absolute)
    VG, groups, ag = C.group_votes(V, g)
    F['R1'], post['R1'], prev_r1 = C.spectral_count(cell, VG, ag, s); score['R1'] = s
    # V: within-group SML votes
    VS, agS, info = sml_group_votes(V, g)
    F['V'], post['V'], prev_v = C.spectral_count(cell, VS, agS, s); score['V'] = s
    diag['V'] = dict(prev=prev_v, groups=info, prev_dsem=C.dsem_prev(VS, agS))
    diag['R1'] = dict(prev=prev_r1, K=int(d['K']), groups=g.tolist())
    # continuous group scores
    xi = np.asarray(d['virtual_classifiers'], float)
    xi = np.column_stack([(x if np.corrcoef(x, s)[0, 1] >= 0 else -x) for x in xi.T])
    xi = (xi - xi.mean(0)) / xi.std(0)
    ax = int(np.flatnonzero(groups == g[0])[0])
    diag['TENSOR'] = dict(prev=float(M.spectral_binary(xi, anchor=ax)['prevalence']))
    for m in ('M0', 'M1', 'M2'):
        r = MX.fit_best(xi, ax, off=off if m == 'M2' else None, model=m)
        p = r['post']; post[m] = p
        F[f'{m}_s'] = kflags(cell, p, s); score[f'{m}_s'] = s
        F[f'{m}_p'] = kflags(cell, p, p); score[f'{m}_p'] = p
        diag[m] = dict(prev=r['prev'], loglik=r['loglik'], bic=r['bic'], kappa=r['kappa'], iters=r['iters'], starts=r['starts'],
                       label_ece=C.label_ece(p, cell.err, cell.keep),
                       rho_post_s=float(spearmanr(p, s).statistic),
                       rho_post_position=float(spearmanr(p, np.arange(len(p)) - off[cell.aid]).statistic),
                       rho_post_answer_len=float(spearmanr(p, np.diff(off)[cell.aid]).statistic),
                       label_pooled_auc=float(__import__('sklearn.metrics', fromlist=['roc_auc_score']).roc_auc_score(cell.err[cell.keep], p[cell.keep])))
    for a in ('R0', 'R1', 'V'):
        diag.setdefault(a, {})['label_ece'] = C.label_ece(post[a], cell.err, cell.keep)
    st = {a: C.stats(cell, score[a], f) for a, f in F.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    ka = cell.keep[off[:-1]] & cell.ans_eval
    tk = np.add.reduceat((cell.err & cell.keep).astype(int), off[:-1])
    out = {}
    for a, f in F.items():
        kf = np.add.reduceat((f & cell.keep).astype(int), off[:-1])
        out[a] = dict(**C.point(cell, st[a], f), spearman_k_true=float(spearmanr(kf[ka], tk[ka]).statistic))
        for b in ('R1', 'R0', 'AUTO+GAP'):
            if a != b and not (a == 'R0' and b == 'R1') and not (a == 'AUTO+GAP'):
                out[a][f'minus_{b}'] = S8.boot(c, st[a], st[b], Wa)
    out['_diag'] = diag; out['_truth_label_diag'] = C.label_truth(cell)
    return out


def main():
    prms = sys.argv[1:] or list(M.PRMS); res = {}
    for p in prms:
        t = time.time(); r = res[p] = run(p)
        print(p, f'{time.time() - t:.0f}s', 'true prev', round(r['_truth_label_diag']['prevalence'], 3), flush=True)
        for a, o in r.items():
            if a.startswith('_'):
                continue
            print(f"   {a:9s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f} rho_k {o['spearman_k_true']:.3f}"
                  + ''.join(f"  -{k[6:]} {o[k]['official']['delta']:+.2f}{np.round(o[k]['official']['ci'], 2)}" for k in o if k.startswith('minus_')), flush=True)
        for a, dd in r['_diag'].items():
            print(f"   [{a}] " + ', '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in dd.items() if k not in ('groups',)), flush=True)
    if len(prms) == len(M.PRMS):
        (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')
