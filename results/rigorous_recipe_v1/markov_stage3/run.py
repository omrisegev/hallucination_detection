"""Stage 3 of the rigorous recipe: Markov inside the estimation, on both carries C10 and C13 (Omri 2026-11-06).

3.0 diagnostics (label-free unless named label_*): lag profile of the group votes VG and of the continuous group
    scores XG (lags 1-4, within answers), plain and permutation-null corrected; share of C_1 explained by
    rho_1 u u^T; validity C_2 ~ lambda C_1 with a bootstrap CI; labelled: true a, b, pi_1, label lag profile and the
    reliability of each carry's posterior.
3.2 the estimator inside each carry: lambda from lag 1 (plain = rho_1, or corrected = permutation-null solve),
    (a, b, pi_inf) from the length equation with pi_1 from first-step moments, then forward-backward with the carry's
    own group-vote emissions (tau = 1, or tau = 1/DEFF from the C_0 residual). Readouts, ONE change each:
      COUNT  k = round(sum_answer q), ranking unchanged (carry rank)
      RANK   ranking by q, count unchanged (carry k = round(sum P))
    Arm names: <carry>.<lambda>.<tau>.<readout>, e.g. C10.corr.t1.RANK.
References: the carry itself; EM-HMM (Step 494's estimator) on the carry's emissions as context; step position as a
    labelled simple control (later step = more suspicious; prior knowledge, never a candidate).
Parity: the carries are recomputed by group_gap_vote/run.py:method (arms 'C10', 'GV') and asserted against
    orientation_c10/RESULTS.json and group_gap_vote/RESULTS.json; the HMM with a = b = pi_1 = prevalence and tau = 1
    must equal the carry's posterior.
python run.py [bench prm rep] -> RESULTS.json, run.log
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import markov as MK  # noqa: E402
import rr_common as C  # noqa: E402
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


G = _load('rr_ggv_run', HERE.parent / 'group_gap_vote/run.py')
H = _load('hmm494', HERE.parents[1] / 'hmm_fill_v1/hmm.py')
R10, W, E, S8, M, SC, K = G.R10, G.W, C.E, C.S8, C.M, G.SC, C.K
REF10 = json.loads((HERE.parent / 'orientation_c10/RESULTS.json').read_text())
REF13 = json.loads((HERE.parent / 'group_gap_vote/RESULTS.json').read_text())
CARRIES = {'C10': 'C10', 'C13': 'GV'}
LAGS = (1, 2, 3, 4)


def carry(c, X, ab, arm):
    """group_gap_vote.method, additionally returning the continuous group scores XG and the spectral fit."""
    from types import SimpleNamespace
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    groups = np.unique(g[g >= 0]); ag = None; VG, XG = [], []
    for k in groups:
        idx = np.flatnonzero(g == k)
        if len(idx) >= 3:
            la = int(np.flatnonzero(idx == 0)[0]) if 0 in idx else None
            fl, _ = R10.group_flips(Xo[:, idx], la, s)
            for col in idx[fl]:
                Xo[:, col] = -Xo[:, col]
                V[:, col] = -V[:, col] if col in ab else np.where(S8.gap_flags(c, Xo[:, col]), 1., -1.)
        if 0 in idx: ag = len(VG)
        xs = Xo[:, idx].mean(1); xs = (xs - xs.mean()) / xs.std()
        maj = np.where(V[:, idx].mean(1) > 0, 1., -1.); gv = np.where(S8.gap_flags(c, xs), 1., -1.)
        VG.append(gv if arm == 'GV' else maj); XG.append(xs)
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    w = W.lw(sp['psi'], sp['eta']); rank = XG @ w
    k = np.rint(np.add.reduceat(P, c.off[:-1])).astype(int)
    return dict(VG=VG, XG=XG, sp=sp, pi=pi, P=P, w=w, rank=rank, k=k, F0=E.topk_flags(rank, c.off, k), ag=ag)


def lag_profile(x, off, u, n, Wb):
    """Plain and permutation-corrected projections, lags 1-4, with bootstrap draws (answer weights Wb, row 0 = point)."""
    out = {}
    for od in (False, True):
        r = {L: MK.rho(x, off, u, L, od, w=Wb) for L in LAGS}
        p = {L: MK.rho(x, off, u, L, od, perm=True, w=Wb) for L in LAGS}
        out['offdiag' if od else 'all'] = dict(rho={L: float(r[L][0]) for L in LAGS}, perm={L: float(p[L][0]) for L in LAGS}, _r=r, _p=p)
    a = out['all']
    lam_c, clip = MK.corrected_lambda(a['rho'][1] - a['perm'][1], n)
    r1, r2 = a['_r'][1], a['_r'][2]
    vp = r2 - r1 * r1                                       # plain validity: rho_2 - rho_1^2 (C_2 ~ lambda C_1, lambda = rho_1)
    out['lam_plain'] = float(r1[0]); out['lam_plain_offdiag'] = out['offdiag']['rho'][1]
    out['lam_corr'] = lam_c; out['lam_corr_clipped'] = bool(clip)
    out['valid_plain'] = dict(d=float(vp[0]), ci=np.quantile(vp[1:], [.025, .975]).tolist())
    # corrected validity: observed rho_2 - perm_2 against the chain's prediction at lam_c (lam_c held fixed in draws)
    vc = (a['_r'][2] - a['_p'][2]) - MK.predicted_corrected(lam_c, n, 2)
    out['valid_corr'] = dict(d=float(vc[0]), ci=np.quantile(vc[1:], [.025, .975]).tolist())
    out['pred_corr'] = {L: float(MK.predicted_corrected(lam_c, n, L)) for L in LAGS}
    for k in ('all', 'offdiag'):
        out[k].pop('_r'); out[k].pop('_p')
    return out


def rank_one_share(x, off, u, rho1):
    C1 = MK.lag_matrix(x, off, 1); R = np.outer(u, u)
    return float(1 - ((C1 - rho1 * R) ** 2).sum() / (C1 ** 2).sum())


def label_chain(c, keep, err):
    off = c.off; pos, n = MK.positions(off)
    i = np.flatnonzero((pos < np.repeat(n, n) - 1) & keep); j = i + 1
    y0, y1 = err[i], err[j]
    pi = float(err[keep].mean()); f = off[:-1][keep[off[:-1]]]
    prof = {}
    for L in LAGS:
        ii = np.flatnonzero((pos < np.repeat(n, n) - L) & keep)
        prof[L] = float(np.corrcoef(err[ii], err[ii + L])[0, 1])
    return dict(a=float(y1[y0].mean()), b=float(y1[~y0].mean()), pi=pi, pi1=float(err[f].mean()), lag_corr=prof)


def label_reliability(p, err, m, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.searchsorted(edges, p[m], 'right') - 1, 0, bins - 1)
    y = err[m].astype(float); pm = p[m]
    rows = [dict(lo=float(edges[b]), n=int((idx == b).sum()), mean_p=float(pm[idx == b].mean()), err_rate=float(y[idx == b].mean()))
            for b in range(bins) if (idx == b).any()]
    return dict(bins=rows, ece=float(sum(abs(r['mean_p'] - r['err_rate']) * r['n'] for r in rows) / m.sum()))


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off; n = np.diff(off)
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval
    mstep = keep & np.repeat(ans_eval, n)
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]

    def summarize(stt, F):
        kf = np.add.reduceat((F & keep).astype(int), off[:-1])
        return dict(**S8.point(c, stt), flags_over_errors=float(kf[ka].sum() / tk[ka].sum()),
                    zero_flag_answers=float((kf[ka] == 0).mean()), mae_k=float(np.abs(kf[ka] - tk[ka]).mean()),
                    over_cap_err=float((tk[ka] > np.ceil(n[ka] / 2)).mean()))
    res = dict(_label=label_chain(c, keep, err))
    pos, _ = MK.positions(off)
    for cname, arm in CARRIES.items():
        r = carry(c, X, ab, arm); ref = G.method(c, X, ab, arm)
        assert np.array_equal(r['rank'], ref['rank']) and np.array_equal(r['F0'], ref['F0']) and np.array_equal(r['P'], ref['P']), f'parity {cname} {bench} {prm}'
        stc = st(r['rank'], r['F0']); o = {cname: summarize(stc, r['F0'])}
        refj = (REF10[f'{bench}|{prm}|{rep}']['C10_0'] if cname == 'C10' else REF13[f'{bench}|{prm}|{rep}']['GV'])
        assert abs(o[cname]['gap_prmscore'] - refj['gap_prmscore']) < 1e-9, f'json parity {cname} {bench} {prm}'
        VG, XG, sp, pi = r['VG'], r['XG'], r['sp'], r['pi']
        xv = VG - VG.mean(0); u = sp['u']
        ux = rank_one_offdiag(np.cov(XG.T), anchor=r['ag']); xx = XG - XG.mean(0)
        dv = lag_profile(xv, off, u, n, Wa)
        dx = lag_profile(xx, off, ux, n, Wa)
        diag = dict(K=int(VG.shape[1]), prevalence=float(sp['prevalence']), vote_rate=float((VG > 0).mean()),
                    collapse=bool(sp['prevalence'] > .5 or (r['ag'] is not None and r['w'][r['ag']] < 0)),
                    votes=dv, scores=dx, share_C1_votes=rank_one_share(xv, off, u, dv['lam_plain']),
                    share_C1_scores=rank_one_share(xx, off, ux, dx['lam_plain']))
        pi1 = MK.first_step_prevalence(VG, off, sp['delta'], sp['eta'])
        C0 = xv.T @ xv / len(xv); deff = MK.design_effect(C0, u, r['w']); tau = float(min(1., 1. / deff)) if deff > 0 else 1.
        diag.update(pi1=pi1, deff=deff, tau=tau)
        le1, le0 = H.log_emissions(VG, sp['psi'], sp['eta'])
        q0, _, _, _ = H.forward_backward(le1, le0, off, pi, pi, pi)
        assert np.abs(q0 - r['P']).max() < 1e-9, f'hmm parity {cname} {bench} {prm}: {np.abs(q0 - r["P"]).max()}'
        chains = {}
        for lname, lam in (('plain', dv['lam_plain']), ('corr', dv['lam_corr'])):
            a_, b_, pinf, cl = MK.chain_from_moments(lam, pi, pi1, n)
            chains[lname] = dict(lam=lam, a=a_, b=b_, pi_inf=pinf, clipped=cl)
        diag['chains'] = chains
        stt = {cname: stc}
        for lname, ch in chains.items():
            for tname, t in (('t1', 1.), ('tsoft', tau)):
                q, _, _, _ = H.forward_backward(t * le1, t * le0, off, pi1, ch['a'], ch['b'])
                kq = np.rint(np.add.reduceat(q, off[:-1])).astype(int)
                rq = q + 1e-9 * (r['rank'] - r['rank'].min()) / np.ptp(r['rank'])
                for rd, (score, F) in (('COUNT', (r['rank'], E.topk_flags(r['rank'], off, kq))),
                                       ('RANK', (rq, E.topk_flags(rq, off, r['k'])))):
                    nm = f'{cname}.{lname}.{tname}.{rd}'; stt[nm] = st(score, F)
                    o[nm] = summarize(stt[nm], F); o[nm]['minus_carry'] = S8.boot(c, stt[nm], stc, Wa)
                    if rd == 'RANK':
                        o[nm]['label_reliability'] = label_reliability(q, err, mstep)
                        o[nm]['label_ece'] = o[nm]['label_reliability']['ece']
        qe, em = H.em(le1, le0, off, start=pi)
        diag['EM'] = {k: v for k, v in em.items()}
        rq = qe + 1e-9 * (r['rank'] - r['rank'].min()) / np.ptp(r['rank'])
        for rd, (score, F) in (('COUNT', (r['rank'], E.topk_flags(r['rank'], off, np.rint(np.add.reduceat(qe, off[:-1])).astype(int)))),
                               ('RANK', (rq, E.topk_flags(rq, off, r['k'])))):
            nm = f'{cname}.EM.{rd}'; stt[nm] = st(score, F); o[nm] = summarize(stt[nm], F); o[nm]['minus_carry'] = S8.boot(c, stt[nm], stc, Wa)
        ps = pos + 1e-6 * (r['rank'] - r['rank'].min()) / np.ptp(r['rank'])
        Fp = E.topk_flags(ps, off, r['k']); nm = f'{cname}.label_POSITION'; stt[nm] = st(ps, Fp)
        o[nm] = summarize(stt[nm], Fp); o[nm]['minus_carry'] = S8.boot(c, stt[nm], stc, Wa)
        diag['label_reliability_carry'] = label_reliability(r['P'], err, mstep)
        o['_diag'] = diag; res[cname] = o
    return res


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    out = {}
    for b, p, rep in cells:
        t = time.time(); r = out[f'{b}|{p}|{rep}'] = run(b, p, rep); lb = r['_label']
        print(f"{b} {p} {rep} {time.time() - t:.0f}s parity OK | TRUE a {lb['a']:.3f} b {lb['b']:.3f} lam {lb['a'] - lb['b']:.3f} pi {lb['pi']:.3f} pi1 {lb['pi1']:.3f}"
              f" lagcorr {[round(v, 3) for v in lb['lag_corr'].values()]}", flush=True)
        for cn in CARRIES:
            o = r[cn]; d = o['_diag']; dv = d['votes']
            print(f"  {cn}: PRMS {o[cn]['gap_prmscore']:.2f} wAUC {o[cn]['within_auc']:.3f} prev {d['prevalence']:.3f} pi1 {d['pi1']:.3f} K {d['K']} tau {d['tau']:.3f} (deff {d['deff']:.4f})"
                  f" collapse {d['collapse']} ECE {d['label_reliability_carry']['ece']:.3f}", flush=True)
            print(f"     votes rho {[round(v, 3) for v in dv['all']['rho'].values()]} perm {[round(v, 3) for v in dv['all']['perm'].values()]}"
                  f" lam plain {dv['lam_plain']:.3f} od {dv['lam_plain_offdiag']:.3f} corr {dv['lam_corr']:.3f}{'(clip)' if dv['lam_corr_clipped'] else ''}"
                  f" valid plain {dv['valid_plain']['d']:+.3f}{np.round(dv['valid_plain']['ci'], 3)} corr {dv['valid_corr']['d']:+.3f}{np.round(dv['valid_corr']['ci'], 3)}"
                  f" share C1 {d['share_C1_votes']:.2f}", flush=True)
            dx = d['scores']
            print(f"     scores rho {[round(v, 3) for v in dx['all']['rho'].values()]} perm {[round(v, 3) for v in dx['all']['perm'].values()]}"
                  f" lam plain {dx['lam_plain']:.3f} corr {dx['lam_corr']:.3f} share C1 {d['share_C1_scores']:.2f}", flush=True)
            print('     chains', {k: (round(v['a'], 3), round(v['b'], 3), v['clipped']) for k, v in d['chains'].items()},
                  'EM', (round(d['EM']['pi'], 3), round(d['EM']['a'], 3), round(d['EM']['b'], 3)), flush=True)
            for nm, v in o.items():
                if nm.startswith('_') or nm == cn:
                    continue
                m_ = v['minus_carry']
                print(f"     {nm:22s} {v['gap_prmscore']:.2f} wAUC {v['within_auc']:.3f} fl/err {v['flags_over_errors']:.2f}"
                      f"  d {m_['official']['delta']:+.2f}{np.round(m_['official']['ci'], 2)} dAUC {m_['auc']['delta']:+.4f}"
                      + (f" ECE {v['label_ece']:.3f}" if 'label_ece' in v else ''), flush=True)
    if len(sys.argv) == 1:
        (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')
