"""Within-group rule (C6 added 2026-11-04 at Omri's request: first-eigenvector weights, min 0): equal weights (C4) vs SML (C5), with the SAME rule on the ranking side and the count side.

Common to both (one cell, label-free): L-SML on the inputs -> partition g and orientation (sign of corr with s);
binary votes (GAP, PRM p>.5); cross-group spectral fit (Jaffe 2015) on the group votes -> psi_k, eta_k, pi;
count k = max(1, round(sum posterior)) (suffix _0: k = round(sum posterior), zero allowed); top-k by the ranking.
  C4 (frozen, Step 497)  within group: majority vote (count side) / plain mean of standardized members (ranking side).
  C5                     within group: the group's own spectral fit on its members' votes -> member weights
                         w_i = (logit psi_i + logit eta_i)/2; group vote = MAP of that fit (Jaffe 2016 Alg. 2 line 5);
                         ranking side = sum_i w_i x_i on the standardized members. Groups of <= 2 members are not
                         identifiable (Jaffe 2016), so they keep equal weights (declared).
  Ranking in both: sum_k w_k xbar_k, w_k = (logit psi_k + logit eta_k)/2 from the cross fit.
Representations: PRMBench R1 (Omri's stage-1 choice) and R0 (stored answer-z channels, the only one available for
Socratic: its raw channels are not here yet, so Socratic runs R0 for C4/C5/recipe alike).
python run.py -> RESULTS.json, run.log
"""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rr_common as C  # noqa: E402
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402
E, S8, M, SC, K, S1 = C.E, C.S8, C.M, C.SC, C.K, C.S1


def lw(psi, eta):
    psi, eta = np.clip(psi, 1e-3, 1 - 1e-3), np.clip(eta, 1e-3, 1 - 1e-3)
    return .5 * (np.log(psi / (1 - psi)) + np.log(eta / (1 - eta)))


def load(bench, prm, rep):
    if bench == 'prmbench':
        cell = C.Cell(prm)
        if rep == 'R1':
            X, ab = C.build_R1(cell)
        else:
            X = np.column_stack([cell.zp, (cell.rawp - cell.rawp.mean()) / cell.rawp.std(), cell.Z]); ab = {1: cell.rawp > .5}
        return cell.c, cell.ans_eval, X, ab, None
    c = E.load('socratic', prm); c.groups = np.array([u.split(':')[-1] for u in c.ids])
    _, ans_eval = K.eval_rows(c, 'socratic')
    Z = E.channels(c, 'N16'); zp = E.answer_z(c.arms[K.prm_arm(c)], c.off); raw = c.arms['PRMPROB']
    X = np.column_stack([zp, (raw - raw.mean()) / raw.std(), Z])
    return c, ans_eval, X, {1: raw > .5}, c.keep


def method(c, X, ab, rule):
    off = c.off
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    groups = np.unique(g[g >= 0]); ag = None
    VG, XG, info = [], [], {}
    for k in groups:
        idx = np.flatnonzero(g == k); Vk, Xk = V[:, idx], Xo[:, idx]
        if rule in ('SPLIT', 'CLIP', 'DROP') and len(idx) >= 3:
            # Jaffe 2016 model: members cond. independent given alpha_k, all oriented better than random
            # => first eigenvector u has all entries > 0. SPLIT: a group violating this has no common alpha_k,
            # so each member becomes its own singleton group. CLIP (control): keep group, set u_i<0 to 0.
            u = rank_one_offdiag(np.cov(Vk.T), anchor=0)
            if rule == 'DROP' and u.min() <= 0 and 0 not in idx:
                # C9: a group with no rank-one structure is excluded from the cross-group fit and the ranking
                info[int(k)] = dict(size=len(idx), dropped=True, u=np.round(u, 3).tolist()); continue
            if rule == 'SPLIT' and u.min() <= 0:
                info[int(k)] = dict(size=len(idx), split=True, u=np.round(u, 3).tolist())
                for j, col in enumerate(idx):
                    if col == 0: ag = len(VG)
                    VG.append(Vk[:, j]); xs = Xk[:, j]; XG.append((xs - xs.mean()) / xs.std())
                continue
            u = np.clip(u, 0, None); u = u / u.mean()
            vote = np.where(Vk @ u > 0, 1., -1.); xs = Xk @ u
            info[int(k)] = dict(size=len(idx), split=False, u_over_mean=np.round(u, 3).tolist())
            if 0 in idx: ag = len(VG)
            VG.append(vote); XG.append((xs - xs.mean()) / xs.std()); continue
        if 0 in idx: ag = len(VG)
        if rule == 'SML' and len(idx) >= 3:
            sp = M.spectral_binary(Vk, anchor=0); w = lw(sp['psi'], sp['eta'])
            pk = float(np.clip(sp['prevalence'], .01, .99))
            vote = np.where(SC.posterior(Vk, sp['psi'], sp['eta'], pk) > .5, 1., -1.)
            xs = Xk @ w; info[int(k)] = dict(size=len(idx), w=np.round(w, 3).tolist(), prev=pk)
        elif rule == 'EIG' and len(idx) >= 3:
            # the ONLY change vs EQ: weight members by the first eigenvector u of the group's vote covariance
            # (off-diagonal rank-one fit, Parisi 2014); same u on both sides; no bias term (threshold 0 as in majority)
            u = rank_one_offdiag(np.cov(Vk.T), anchor=0); u = u / u.mean()
            vote = np.where(Vk @ u > 0, 1., -1.); xs = Xk @ u
            info[int(k)] = dict(size=len(idx), u_over_mean=np.round(u, 3).tolist(),
                                cos_to_equal=float(u.sum() / np.sqrt(len(u) * (u @ u))))
        else:
            vote = np.where(Vk.mean(1) > 0, 1., -1.); xs = Xk.mean(1); info[int(k)] = dict(size=len(idx), rule='equal')
        VG.append(vote); XG.append((xs - xs.mean()) / xs.std())
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    rank = XG @ lw(sp['psi'], sp['eta'])
    ksum = np.add.reduceat(P, off[:-1])
    F1 = E.topk_flags(rank, off, np.maximum(1, np.rint(ksum)).astype(int))
    F0 = E.topk_flags(rank, off, np.rint(ksum).astype(int))
    return dict(rank=rank, F1=F1, F0=F0, prev=float(sp['prevalence']), groups=info, K=int(VG.shape[1]),
                cross_w=np.round(lw(sp['psi'], sp['eta']), 3).tolist(), s=s, V=V, g=g)


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = load(bench, prm, rep); off = c.off
    keep = c.keep.astype(bool); err = c.err.astype(bool)

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    s_auto, _ = S8.auto(E.channels(c, 'N16'), E.answer_z(c.arms[K.prm_arm(c)], off))
    S1.gate(f'{bench} {prm} AUTO', S8.point(c, S8.stats(c, s_auto, ans_eval))['gap_prmscore'], S1.S8_REF[(bench, prm)]['gap_prmscore'])
    F = {'AUTO+GAP': S8.gap_flags(c, s_auto)}; score = {'AUTO+GAP': s_auto}; diag = {}
    for rule, name in (('EQ', 'C4'), ('SML', 'C5'), ('EIG', 'C6'), ('SPLIT', 'C7'), ('CLIP', 'C8'), ('DROP', 'C9')):
        r = method(c, X, ab, rule)
        F[name], score[name] = r['F1'], r['rank']; F[name + '_0'], score[name + '_0'] = r['F0'], r['rank']
        diag[name] = {k: r[k] for k in ('prev', 'groups', 'K', 'cross_w')}
    # lsml_rank: the representation's own L-SML ranking with the same count (R0 rep = the locked recipe, R1 rep = R1)
    s, g = r['s'], r['g']; VG, _, ag0 = C.group_votes(r['V'], g)
    p, prev0 = A18spectral(VG, ag0)
    F['lsml_rank'] = E.topk_flags(s, off, np.maximum(1, np.rint(np.add.reduceat(p, off[:-1]))).astype(int)); score['lsml_rank'] = s
    diag['lsml_rank'] = dict(prev=prev0)
    stt = {a: st(score[a], f) for a, f in F.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    ka = keep[off[:-1]] & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1])
    out = {}
    for a, f in F.items():
        kf = np.add.reduceat((f & keep).astype(int), off[:-1])
        out[a] = dict(**S8.point(c, stt[a]), flags_over_errors=float(kf[ka].sum() / tk[ka].sum()),
                      label_rho_k=float(spearmanr(kf[ka], tk[ka]).statistic), zero_flag_answers=float((kf[ka] == 0).mean()))
    for a, b in (('C9_0', 'C4_0'), ('C9_0', 'C6_0'), ('C9_0', 'lsml_rank'), ('C9_0', 'AUTO+GAP'), ('C7_0', 'C4_0'), ('C8_0', 'C4_0'), ('C7_0', 'C6_0'), ('C7_0', 'lsml_rank'), ('C7_0', 'AUTO+GAP'), ('C6_0', 'C4_0'), ('C6_0', 'lsml_rank'), ('C4_0', 'lsml_rank'), ('C6_0', 'AUTO+GAP'), ('C4', 'lsml_rank'), ('C5', 'lsml_rank'), ('C5', 'C4'), ('C4_0', 'C4'), ('C5_0', 'C5'), ('C4', 'AUTO+GAP'), ('C5', 'AUTO+GAP')):
        out[a][f'minus_{b}'] = S8.boot(c, stt[a], stt[b], Wa)['official']
    out['_diag'] = diag
    out['_label'] = dict(true_prev=float(err[keep].mean()), clean_answers=float((tk[ka] == 0).mean()))
    return out


def A18spectral(VG, ag):
    return C.A18.spectral(VG, ag)


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('prmbench', p, 'R0') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    res = {}
    for b, p, rep in cells:
        t = time.time(); r = res[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(b, p, rep, f'{time.time() - t:.0f}s', r['_label'], {k: (v['prev'], v.get('K')) for k, v in r['_diag'].items()}, flush=True)
        for a, o in r.items():
            if a.startswith('_'):
                continue
            print(f"   {a:9s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f} rho_k {o['label_rho_k']:.3f} zero {o['zero_flag_answers']:.2f}"
                  + ''.join(f"  -{k[6:]} {o[k]['delta']:+.2f}{np.round(o[k]['ci'], 2)}" for k in o if k.startswith('minus_')), flush=True)
        for nm in ('C9',):
            print(f'   {nm} groups', r['_diag'][nm]['groups'], flush=True)
    if len(sys.argv) == 1:
        (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')
