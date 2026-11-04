"""Feasibility prototype: one estimator for ranking and count. Label use: evaluation + label_* diagnostics only."""
import sys, json, time
import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, '/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1')
import rr_common as C
E, S8, M, SC = C.E, C.S8, C.M, C.SC

def kflags(cell, q, rank):
    k = np.maximum(1, np.rint(np.add.reduceat(q, cell.off[:-1]))).astype(int)
    return E.topk_flags(rank, cell.off, k)

def logit(p): p = np.clip(p, 1e-9, 1 - 1e-9); return np.log(p / (1 - p))


def afull(V, g, ag):
    groups = np.unique(g[g >= 0]); L1, L0, A = [], [], []
    info = {}
    for k in groups:
        Vk = V[:, g == k]
        if Vk.shape[1] >= 3:
            sp = M.spectral_binary(Vk, anchor=0)
            ps, et = np.clip(sp['psi'], 1e-3, 1 - 1e-3), np.clip(sp['eta'], 1e-3, 1 - 1e-3)
            pk = float(np.clip(sp['prevalence'], .01, .99))
            l1 = np.where(Vk > 0, np.log(ps), np.log(1 - ps)).sum(1)
            l0 = np.where(Vk > 0, np.log(1 - et), np.log(et)).sum(1)
            a = np.where(l1 + np.log(pk) > l0 + np.log(1 - pk), 1., -1.)
            info[int(k)] = dict(size=int(Vk.shape[1]), prev=pk)
        else:
            a = np.where(Vk.mean(1) > 0, 1., -1.)
            l1 = np.where(a > 0, 0., -30.); l0 = np.where(a > 0, -30., 0.)
            info[int(k)] = dict(size=int(Vk.shape[1]), rule='deterministic mean>0')
        L1.append(l1); L0.append(l0); A.append(a)
    A = np.column_stack(A); sp = M.spectral_binary(A, anchor=ag)
    ps, et = np.clip(sp['psi'], 1e-3, 1 - 1e-3), np.clip(sp['eta'], 1e-3, 1 - 1e-3)
    pr = float(np.clip(sp['prevalence'], .01, .99))
    lo = np.full(len(V), np.log(pr / (1 - pr)))
    for j, (l1, l0) in enumerate(zip(L1, L0)):
        lo += np.logaddexp(np.log(ps[j]) + l1, np.log(1 - ps[j]) + l0) - np.logaddexp(np.log(1 - et[j]) + l1, np.log(et[j]) + l0)
    info['cross_prev'] = float(sp['prevalence'])
    return 1 / (1 + np.exp(-lo)), A, info

def run(prm):
    cell = C.Cell(prm); c, off = cell.c, cell.off
    X, absolute = C.build_R1(cell)
    s, g, d = C.lsml(X, X[:, 0]); V = C.votes(cell, X, s, absolute)
    VG, groups, ag = C.group_votes(V, g)
    F, score, Q, D = {}, {}, {}, {}
    F['R1'], P, prev = C.spectral_count(cell, VG, ag, s); score['R1'] = s; Q['R1'] = P
    sr = (s - s.mean()) / s.std()
    # reference: count from the same continuous score via GAP
    F['s+GAP'] = S8.gap_flags(c, s); score['s+GAP'] = s; Q['s+GAP'] = None
    # A: one binary posterior P(y | group votes) ranks AND counts
    F['A_pure'] = kflags(cell, P, P); score['A_pure'] = P; Q['A_pure'] = P
    a_tb = logit(P) + 1e-6 * sr
    F['A_tb'] = kflags(cell, P, a_tb); score['A_tb'] = a_tb; Q['A_tb'] = P
    # A_dsem: same, cross-stage by DS-EM instead of spectral
    from spectral_utils.binary_view_estimation import dawid_skene_binary
    ds = dawid_skene_binary(VG, anchor=ag); Pd = 1 / (1 + np.exp(-ds['logodds']))
    F['A_dsem_tb'] = kflags(cell, Pd, logit(Pd) + 1e-6 * sr); score['A_dsem_tb'] = logit(Pd) + 1e-6 * sr; Q['A_dsem_tb'] = Pd
    D['A_dsem_prev'] = float(ds['prevalence'])
    # B: calibrate s to the spectral posterior; q = f(s) monotone ranks AND counts
    qi = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(s, P).predict(s)
    F['B_iso'] = kflags(cell, qi, qi + 1e-9 * sr); score['B_iso'] = qi + 1e-9 * sr; Q['B_iso'] = qi
    # B_logit: parametric q = sigmoid(a s + b), fit by soft-target logistic (cross-entropy to P)
    from scipy.optimize import minimize
    def nll(t):
        z = t[0] * sr + t[1]; return np.mean(np.logaddexp(0, z) - P * z)
    t = minimize(nll, [1., -1.], method='BFGS').x; ql = 1 / (1 + np.exp(-(t[0] * sr + t[1])))
    F['B_logit'] = kflags(cell, ql, ql); score['B_logit'] = ql; Q['B_logit'] = ql; D['B_logit_ab'] = t.tolist()

    # A_full: Jaffe 2016 eq. 19 marginal likelihood, alpha_k integrated out (one generative model, member-level votes)
    Pf, Ah, Dg = afull(V, g, ag)
    F['A_full'] = kflags(cell, Pf, logit(Pf) + 1e-6 * sr); score['A_full'] = logit(Pf) + 1e-6 * sr; Q['A_full'] = Pf
    D['A_full'] = Dg

    # C: shared groups AND within-group weights: alpha_k = GAP(xi_k) on the L-SML virtual classifiers
    xi = np.asarray(d['virtual_classifiers'], float)
    xi = np.column_stack([(x if np.corrcoef(x, s)[0, 1] >= 0 else -x) for x in xi.T])
    xa = np.column_stack([E.answer_z(x, off) for x in xi.T])
    AC = np.column_stack([np.where(S8.gap_flags(c, x), 1., -1.) for x in xa.T])
    spc = M.spectral_binary(AC, anchor=ag); prc = float(np.clip(spc['prevalence'], .01, .99))
    PC = SC.posterior(AC, spc['psi'], spc['eta'], prc)
    F['C1'] = kflags(cell, PC, s); score['C1'] = s; Q['C1'] = PC
    ps, et = np.clip(spc['psi'], 1e-3, 1 - 1e-3), np.clip(spc['eta'], 1e-3, 1 - 1e-3)
    w = .5 * (np.log(ps / (1 - ps)) + np.log(et / (1 - et)))
    s2 = ((xi - xi.mean(0)) / xi.std(0)) @ w
    F['C2'] = kflags(cell, PC, s2); score['C2'] = s2; Q['C2'] = PC
    # C2 with R1's vote posterior (only the cross weights from the count model)
    spr = M.spectral_binary(VG, anchor=ag)
    ps, et = np.clip(spr['psi'], 1e-3, 1 - 1e-3), np.clip(spr['eta'], 1e-3, 1 - 1e-3)
    wr = .5 * (np.log(ps / (1 - ps)) + np.log(et / (1 - et)))
    s3 = ((xi - xi.mean(0)) / xi.std(0)) @ wr
    F['C3_R1votes'] = kflags(cell, P, s3); score['C3_R1votes'] = s3; Q['C3_R1votes'] = P

    # C4: same algebra as the count on both sides: unweighted within-group mean (of oriented, standardized
    # members), NB log-odds cross weights wr from the spectral fit of R1's group votes. Count = R1 posterior.
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    xe = np.column_stack([Xo[:, g == k].mean(1) for k in groups]); xe = (xe - xe.mean(0)) / xe.std(0)
    s4 = xe @ wr
    F['C4_eqwithin'] = kflags(cell, P, s4); score['C4_eqwithin'] = s4; Q['C4_eqwithin'] = P
    D['C'] = dict(prev=float(spc['prevalence']), w=w.tolist(), w_R1votes=wr.tolist(), lsml_cross_w=np.asarray(d.get('cross_weights', [np.nan])).tolist() if 'cross_weights' in d else None)
    # B_ans: per-answer additive shift kept: isotonic on (s) but s answer-uncentred? diagnostic of per-answer spread
    D['label_free'] = dict(spectral_prev=prev, mean_P=float(P.mean()), K=int(d['K']), n_patterns=int(len(np.unique(VG, axis=0))))
    st = {a: C.stats(cell, score[a], f) for a, f in F.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    ka = cell.keep[off[:-1]] & cell.ans_eval
    tk = np.add.reduceat((cell.err & cell.keep).astype(int), off[:-1])
    out = {}
    for a, f in F.items():
        kf = np.add.reduceat((f & cell.keep).astype(int), off[:-1])
        o = dict(**C.point(cell, st[a], f), label_spearman_k=float(spearmanr(kf[ka], tk[ka]).statistic),
                 label_count_mae=float(np.abs(kf - tk)[ka].mean()),
                 est_prev=None if Q[a] is None else float(Q[a][cell.keep].mean()))
        if a != 'R1':
            o['minus_R1'] = S8.boot(c, st[a], st['R1'], Wa)['official']
        out[a] = o
    out['_diag'] = D; out['_label_true_prev'] = float(cell.err[cell.keep].mean())
    return out

if __name__ == '__main__':
    res = {}
    for p in sys.argv[1:]:
        t0 = time.time(); r = res[p] = run(p)
        print(p, f'{time.time()-t0:.0f}s true_prev(label) {r["_label_true_prev"]:.3f}', r['_diag'], flush=True)
        for a, o in r.items():
            if a.startswith('_'): continue
            m = o.get('minus_R1'); ms = '' if m is None else f" dR1 {m['delta']:+.2f} {np.round(m['ci'],2)}"
            ep = 'NA' if o['est_prev'] is None else f"{o['est_prev']:.3f}"
            print(f"  {a:10s} PRMScore {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f} estprev {ep} rho_k {o['label_spearman_k']:.3f} kMAE {o['label_count_mae']:.2f}{ms}", flush=True)
    json.dump(res, open('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/3f0f20a9-5102-4ad9-a8c3-2e667e469556/scratchpad/review2_C/results_v4.json', 'w'), indent=1, default=float)
