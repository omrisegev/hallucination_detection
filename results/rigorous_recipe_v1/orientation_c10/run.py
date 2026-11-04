"""C10 (Step 502): member orientation from the group's own rank-one fit. ONE change vs C4_0.

C4_0 (Step 497/499) orients every member j > 0 by sign(corr(x_j, s)), where s is the L-SML score; then GAP votes,
equal weights / majority inside each group, one cross-group spectral fit (Jaffe 2015) feeding both the ranking
(sum_k w_k xbar_k, w_k = (logit psi_k + logit eta_k)/2) and the count k = round(sum posterior), min k = 0.

C10 changes only the orientation of members inside groups of >= 3 members:
  u = off-diagonal rank-one fit (Parisi 2014; rank_one_offdiag) of the covariance of the group's CONTINUOUS members,
      as oriented by C4. Continuous, because GAP votes are not sign-symmetric (the vote of -x is not -vote(x)).
  Under Jaffe 2016 (members better than random, conditionally independent given alpha_k) every entry of u has the
  same sign; the sign pattern of u is identified up to one global sign.
  Global sign of u: if the group holds column 0 (the PRM, never reoriented) u[col 0] > 0; otherwise the sign that
  flips the fewest members (the group keeps its C4 orientation as a whole); an exact tie keeps the sign under which
  the reoriented group mean has corr >= 0 with s.
  Members with u_i < 0 are negated (continuous column) and their GAP vote is recomputed on the negated column.
  A member with a fixed absolute vote (raw PRM p > .5) would have its vote negated; the run records whether it happens.
Everything else (partition, s, two-member groups, majority and AND tie, cross fit, count, top-k) is C4_0 code.
Parity: with flipping disabled the function must reproduce W.method(..., 'EQ') bit for bit (asserted per cell).
python run.py -> RESULTS.json, run.log
"""
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rr_common as C  # noqa: E402
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402

_spec = importlib.util.spec_from_file_location('rr_within_run', HERE.parent / 'within_group_sml/run.py')
W = importlib.util.module_from_spec(_spec); sys.modules['rr_within_run'] = W; _spec.loader.exec_module(W)
E, S8, M, SC, K, S1 = C.E, C.S8, C.M, C.SC, C.K, C.S1


def offdiag_residual(S, u):
    """Share of the off-diagonal sum of squares NOT explained by u u^T (sign-free: invariant to flipping members)."""
    off = ~np.eye(len(S), dtype=bool)
    return float((((S - np.outer(u, u))[off]) ** 2).sum() / max((S[off] ** 2).sum(), 1e-300))


def group_flips(Xk, local_anchor, s):
    """Members of one group (n x m, m >= 3, C4-oriented continuous columns) whose sign in the group's rank-one fit
    disagrees with the group. Returns (flip mask, u with the chosen global sign)."""
    u = rank_one_offdiag(np.cov(Xk.T), anchor=local_anchor if local_anchor is not None else 0)
    if local_anchor is None:
        neg, pos = int((u < 0).sum()), int((u > 0).sum())
        if neg > pos:
            u = -u
        elif neg == pos:
            sgn = np.where(u < 0, -1., 1.)
            if np.corrcoef(Xk @ sgn / len(sgn), s)[0, 1] < 0:
                u = -u
    return u < 0, u


def method_c10(c, X, ab, flip=True):
    off = c.off
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    groups = np.unique(g[g >= 0]); ag = None
    VG, XG, info = [], [], {}
    for k in groups:
        idx = np.flatnonzero(g == k)
        gi = dict(size=len(idx), cols=idx.tolist(), rule='equal')
        if len(idx) >= 3:
            Vb = V[:, idx].copy()
            la = int(np.flatnonzero(idx == 0)[0]) if 0 in idx else None
            fl, u = group_flips(Xo[:, idx], la, s)
            gi.update(u_cont=np.round(u, 3).tolist(),
                      cont_residual=offdiag_residual(np.cov(Xo[:, idx].T), u),
                      vote_u_before=np.round(rank_one_offdiag(np.cov(Vb.T), anchor=0), 3).tolist())
            if flip and fl.any():
                for col in idx[fl]:
                    Xo[:, col] = -Xo[:, col]
                    V[:, col] = -V[:, col] if col in ab else np.where(S8.gap_flags(c, Xo[:, col]), 1., -1.)
                gi.update(flipped=idx[fl].tolist(), flipped_absolute=[int(col) for col in idx[fl] if col in ab])
            gi['vote_u_after'] = np.round(rank_one_offdiag(np.cov(V[:, idx].T), anchor=0), 3).tolist()
        Vk, Xk = V[:, idx], Xo[:, idx]
        if 0 in idx: ag = len(VG)
        vote = np.where(Vk.mean(1) > 0, 1., -1.); xs = Xk.mean(1)
        info[int(k)] = gi
        VG.append(vote); XG.append((xs - xs.mean()) / xs.std())
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    rank = XG @ W.lw(sp['psi'], sp['eta'])
    ksum = np.add.reduceat(P, off[:-1])
    F1 = E.topk_flags(rank, off, np.maximum(1, np.rint(ksum)).astype(int))
    F0 = E.topk_flags(rank, off, np.rint(ksum).astype(int))
    return dict(rank=rank, F1=F1, F0=F0, prev=float(sp['prevalence']), groups=info, K=int(VG.shape[1]),
                cross_w=np.round(W.lw(sp['psi'], sp['eta']), 3).tolist(),
                cross_residual=offdiag_residual(np.cov(VG.T), rank_one_offdiag(np.cov(VG.T), anchor=ag)), s=s, V=V, g=g)


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
    keep = c.keep.astype(bool); err = c.err.astype(bool)

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    s_auto, _ = S8.auto(E.channels(c, 'N16'), E.answer_z(c.arms[K.prm_arm(c)], off))
    S1.gate(f'{bench} {prm} AUTO', S8.point(c, S8.stats(c, s_auto, ans_eval))['gap_prmscore'], S1.S8_REF[(bench, prm)]['gap_prmscore'])
    ref = W.method(c, X, ab, 'EQ')                          # C4, the frozen code path
    par = method_c10(c, X, ab, flip=False)                  # parity: C10 code with flipping off == C4
    for key in ('rank', 'F0', 'F1'):
        assert np.array_equal(ref[key], par[key]), f'parity {key} {bench} {prm} {rep}'
    r = method_c10(c, X, ab, flip=True)
    F = {'AUTO+GAP': S8.gap_flags(c, s_auto), 'C4': ref['F1'], 'C4_0': ref['F0'], 'C10': r['F1'], 'C10_0': r['F0']}
    score = {'AUTO+GAP': s_auto, 'C4': ref['rank'], 'C4_0': ref['rank'], 'C10': r['rank'], 'C10_0': r['rank']}
    VG, _, ag0 = C.group_votes(ref['V'], ref['g']); p, prev0 = C.A18.spectral(VG, ag0)
    F['lsml_rank'] = E.topk_flags(ref['s'], off, np.maximum(1, np.rint(np.add.reduceat(p, off[:-1]))).astype(int))
    score['lsml_rank'] = ref['s']
    stt = {a: st(score[a], f) for a, f in F.items()}
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    ka = keep[off[:-1]] & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1])
    out = {}
    for a, f in F.items():
        kf = np.add.reduceat((f & keep).astype(int), off[:-1])
        out[a] = dict(**S8.point(c, stt[a]), flags_over_errors=float(kf[ka].sum() / tk[ka].sum()),
                      label_rho_k=float(spearmanr(kf[ka], tk[ka]).statistic), zero_flag_answers=float((kf[ka] == 0).mean()))
    for a, b in (('C10_0', 'C4_0'), ('C10_0', 'lsml_rank'), ('C10_0', 'AUTO+GAP'), ('C4_0', 'lsml_rank'), ('C10', 'C4')):
        out[a][f'minus_{b}'] = S8.boot(c, stt[a], stt[b], Wa)['official']
    cross_res_c4 = offdiag_residual(*(lambda S: (S, rank_one_offdiag(S, anchor=ag0)))(np.cov(np.column_stack(
        [np.where(ref['V'][:, ref['g'] == k].mean(1) > 0, 1., -1.) for k in np.unique(ref['g'][ref['g'] >= 0])]).T)))
    out['_diag'] = dict(C4=dict(prev=ref['prev'], K=ref['K'], cross_w=ref['cross_w'], cross_residual=cross_res_c4),
                        C10=dict(prev=r['prev'], K=r['K'], cross_w=r['cross_w'], cross_residual=r['cross_residual'],
                                 groups=r['groups']),
                        changed_flags_C10_0_vs_C4_0=int((r['F0'] != ref['F0']).sum()))
    out['_label'] = dict(true_prev=float(err[keep].mean()), clean_answers=float((tk[ka] == 0).mean()))
    return out


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('prmbench', p, 'R0') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    res = {}
    for b, p, rep in cells:
        t = time.time(); r = res[f'{b}|{p}|{rep}'] = run(b, p, rep)
        d = r['_diag']
        print(b, p, rep, f'{time.time() - t:.0f}s prev C4 {d["C4"]["prev"]:.3f} C10 {d["C10"]["prev"]:.3f} true {r["_label"]["true_prev"]:.3f}'
              f' cross_res C4 {d["C4"]["cross_residual"]:.3f} C10 {d["C10"]["cross_residual"]:.3f} changed {d["changed_flags_C10_0_vs_C4_0"]}', flush=True)
        for a, o in r.items():
            if a.startswith('_'):
                continue
            print(f"   {a:9s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f} rho_k {o['label_rho_k']:.3f} zero {o['zero_flag_answers']:.3f}"
                  + ''.join(f"  -{k[6:]} {o[k]['delta']:+.2f}{np.round(o[k]['ci'], 2)}" for k in o if k.startswith('minus_')), flush=True)
        for k, gi in d['C10']['groups'].items():
            if gi['size'] >= 3:
                print(f"   group {k} size {gi['size']} cols {gi['cols']} u_cont {gi['u_cont']} res {gi['cont_residual']:.3f}"
                      f" flipped {gi.get('flipped', [])} vote_u before {gi['vote_u_before']} after {gi['vote_u_after']}", flush=True)
    if len(sys.argv) == 1:
        (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')
