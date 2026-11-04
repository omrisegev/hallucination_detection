"""Threshold study A: label-conditioned histogram atlas of every C10 channel, stability of a fixed per-channel
Youden threshold, and a SUPERVISED-REFERENCE plug-in of label-fitted thresholds into the C10 vote layer.

LABEL USE (read before quoting any number):
  * Every Youden threshold, label orientation, BIC/separation statistic is a LABELLED DIAGNOSTIC.
  * Plug-in arm Y_in*  = thresholds fitted on the SAME cell's labels  -> supervised ceiling, not a candidate.
  * Plug-in arm Y_don* = thresholds fitted on the OTHER benchmark's labels, same PRM -> donor calibration.
  * C10_0 is the label-free reference (adopted carry, min k = 0); its PRMScore must match global_votes_c12.
One PRM per cell: no fit is pooled across PRMs.
python run.py -> ATLAS.json, PLUGIN.json, run.log (stdout)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
RR = HERE.parents[1]
sys.path.insert(0, str(RR))
import rr_common as C  # noqa: E402

_spec = importlib.util.spec_from_file_location('rr_c12_run', RR / 'global_votes_c12/run.py')
R12 = importlib.util.module_from_spec(_spec); sys.modules['rr_c12_run'] = R12; _spec.loader.exec_module(R12)
W, E, S8, M = R12.W, C.E, C.S8, C.M
C12RES = json.loads((RR / 'global_votes_c12/RESULTS.json').read_text())
NB = 60
FBINS = (('low', 0., .15), ('mid', .15, .35), ('high', .35, 1.01))
RNG = np.random.default_rng(0)


def auc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1 = int(y.sum()); n0 = len(y) - n1
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def youden(y, x):
    """LABELLED. Vote = x >= t. Returns t, J, tpr, fpr."""
    fpr, tpr, thr = roc_curve(y, x)
    i = int(np.argmax(tpr - fpr)); t = float(thr[i]) if np.isfinite(thr[i]) else float(x.max() + 1e-9)
    return t, float(tpr[i] - fpr[i]), float(tpr[i]), float(fpr[i])


def f1thr(y, x):
    """LABELLED. Vote = x >= t; t maximizes 50*(F1_err + F1_valid) of the single-channel vote (PRMScore-shaped)."""
    o = np.argsort(-x, kind='stable'); ys = np.asarray(y, bool)[o]; xs = x[o]
    tp = np.cumsum(ys); fp = np.cumsum(~ys); P = ys.sum(); N = len(ys) - P
    fn = P - tp; tn = N - fp
    sc = 2 * tp / (2 * tp + fp + fn) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    last = np.r_[xs[1:] != xs[:-1], True]                          # only cut between distinct values
    sc = np.where(last, sc, -1); i = int(np.argmax(sc))
    return float(xs[i]), float(50 * sc[i])


def bic_stats(x):
    xs = x if len(x) <= 20000 else RNG.choice(x, 20000, replace=False)
    xs = xs.reshape(-1, 1)
    g1 = GaussianMixture(1, random_state=0).fit(xs); g2 = GaussianMixture(2, random_state=0, n_init=2).fit(xs)
    mu = g2.means_.ravel(); sd = np.sqrt(g2.covariances_.ravel())
    D = float(np.sqrt(2) * abs(mu[0] - mu[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2))      # Ashman's D
    return dict(dbic_per_pt=float((g1.bic(xs) - g2.bic(xs)) / len(xs)), ashman_D=D,
                bimodal=bool(g1.bic(xs) > g2.bic(xs) and D > 2), w2=np.round(g2.weights_, 3).tolist())


def channel_atlas(x, err, m, off, wk, ans_eval, fa, c10_sign):
    """All labelled per-channel statistics for one representation of one channel."""
    y = err[m]; a = auc(y, x[m]); sg = 1. if a >= .5 else -1.; xo = sg * x
    wa = E.per_answer_auc(err, xo, off, wk); wa[~ans_eval] = np.nan
    t, J, tpr, fpr = youden(y, xo[m])
    xm = xo[m]; sd = xm.std()
    tf, f1s = f1thr(y, xm)
    lo, hi = np.quantile(xm, [.005, .995]); edges = np.linspace(lo, hi, NB + 1)
    he, _ = np.histogram(xm[y], edges, density=True); hv, _ = np.histogram(xm[~y], edges, density=True)
    ovl = float(np.minimum(he, hv).sum() * (edges[1] - edges[0]))
    d = float((xm[y].mean() - xm[~y].mean()) / np.sqrt(.5 * (xm[y].var() + xm[~y].var())))
    out = dict(label_sign=sg, c10_sign=c10_sign, sign_agree=(None if c10_sign is None else bool(sg == c10_sign)),
               auc_pooled=float(max(a, 1 - a)), auc_within=float(np.nanmean(wa)),
               youden_t=t, youden_t_sd=float(t / sd), youden_q=float((xm < t).mean()), J=J,
               err_above=tpr, valid_above=fpr, flag_rate=float((xm >= t).mean()), true_rate=float(y.mean()),
               balacc=float(.5 * (tpr + 1 - fpr)), cohen_d=d,
               f1_t=tf, f1_t_sd=float(tf / sd), f1_q=float((xm < tf).mean()), f1_score=f1s,
               f1_err_above=float((xm[y] >= tf).mean()), f1_flag_rate=float((xm >= tf).mean()), ovl=ovl, **bic_stats(xm),
               hist=dict(edges=np.round(edges, 4).tolist(), err=np.round(he, 4).tolist(), valid=np.round(hv, 4).tolist()))
    # error-fraction bins: Youden per bin (LABELLED), expressed as pooled quantile and pooled-SD units
    fam = fa[m]; byb = {}
    for name, l, h in FBINS:
        b = (fam > l) & (fam <= h)
        if y[b].sum() > 20 and (~y[b]).sum() > 20:
            tb, Jb, _, _ = youden(y[b], xm[b])
            byb[name] = dict(n=int(b.sum()), t_sd=float(tb / sd), q_pooled=float((xm < tb).mean()), J=Jb,
                             err_mean_sd=float(xm[b & y].mean() / sd), valid_mean_sd=float(xm[b & ~y].mean() / sd))
    clean = fam == 0
    byb['clean_valid_mean_sd'] = float(xm[clean].mean() / sd) if clean.any() else None
    out['by_errfrac'] = byb
    return out


def load_cell(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep)
    off = c.off; aid = np.repeat(np.arange(len(off) - 1), np.diff(off))
    keep = np.asarray(c.keep).astype(bool); err = np.asarray(c.err).astype(bool)
    m = keep & ans_eval[aid]
    nk = np.add.reduceat(keep.astype(int), off[:-1]); ne = np.add.reduceat((err & keep).astype(int), off[:-1])
    fa = (ne / np.maximum(nk, 1))[aid]
    return dict(c=c, ans_eval=ans_eval, X=X, ab=ab, wk=wk, off=off, aid=aid, keep=keep, err=err, m=m, fa=fa)


def main():
    t0 = time.time()
    cells = {}
    atlas, state = {}, {}
    prms = sys.argv[1:] or M.PRMS
    sfx = '' if not sys.argv[1:] else '_smoke'
    for prm in prms:
        for bench, rep in (('prmbench', 'R1'), ('prmbench', 'R0'), ('socratic', 'R0')):
            t = time.time(); L = load_cell(bench, prm, rep)
            s, g, Xo, Vgap = R12.c10_state(L['c'], L['X'], L['ab'])
            signs = np.sign([np.corrcoef(Xo[:, j], L['X'][:, j])[0, 1] for j in range(L['X'].shape[1])])
            L.update(s=s, g=g, Xo=Xo, Vgap=Vgap, signs=signs)
            key = f'{bench}|{prm}|{rep}'; cells[key] = L
            reps = {rep: (L['X'], signs)}
            if bench == 'prmbench' and rep == 'R1':
                B = np.load(C.BUNDLE / f'INPUTS_{prm}.npz'); n34 = [str(v) for v in B['names34']]; r17 = [str(v) for v in B['raw17_names']]
                assert n34[17] == 'raw:PRM' and [v[4:] for v in n34[18:]] == [v[2:] for v in n34[1:17]]
                assert [v.split(':')[-1] for v in r17[1:]] == [v[4:] for v in n34[18:]], (r17, n34)
                G = B['X34'][:, 17:34].astype(float); RAW = B['raw17'].astype(float)
                s17 = np.r_[1., signs[2:]]                                  # C10 sign for PRM (col 0, never flipped) + telemetry
                reps['G'] = (G, s17); reps['RAW'] = (RAW, s17)
                L['G'] = G; L['n17'] = ['PRM'] + [v[4:] for v in n34[18:]]
            for rk, (Xr, sgn) in reps.items():
                nm = (['zp', 'rawp_std'] + [v[2:] for v in map(str, np.load(C.BUNDLE / f'INPUTS_{prm}.npz')['names34'][1:17])]) \
                    if Xr.shape[1] == 18 else L['n17']
                atlas[f'{bench}|{prm}|{rk}'] = {nm[j]: channel_atlas(Xr[:, j], L['err'], L['m'], L['off'], L['wk'], L['ans_eval'], L['fa'], float(sgn[j]))
                                                for j in range(Xr.shape[1])}
            L['names'] = ['zp', 'rawp_std'] + [v[2:] for v in map(str, np.load(C.BUNDLE / f'INPUTS_{prm}.npz')['names34'][1:17])]
            print(f'{key} loaded+atlas {time.time() - t:.0f}s  rows {L["m"].sum()} err_rate {L["err"][L["m"]].mean():.3f}', flush=True)
    (HERE / f'ATLAS{sfx}.json').write_text(json.dumps(atlas, default=float))
    print(f'atlas written {time.time() - t0:.0f}s', flush=True)

    # ---------------------------------------------------------------- plug-in (supervised reference / donor)
    def fit_thr(L, Xin, cols, obj='youden'):
        """LABELLED: per-column threshold on Xin (C10-oriented), vote = Xin >= t; obj youden or f1 (PRMScore-shaped)."""
        th, q = {}, {}
        for j in cols:
            y, x = L['err'][L['m']], Xin[L['m'], j]
            t = youden(y, x)[0] if obj == 'youden' else f1thr(y, x)[0]
            th[j] = t; q[j] = float((x < t).mean())
        return th, q

    def votes_thr(L, Xin, th, absv):
        V = L['Vgap'].copy()
        for j, t in th.items():
            V[:, j] = np.where(Xin[:, j] >= t, 1., -1.)
        for j, v in absv.items():
            V[:, j] = v
        return V

    def votes_q(L, Xin, qs, absv):
        V = L['Vgap'].copy()
        for j, qq in qs.items():
            V[:, j] = np.where(Xin[:, j] >= np.quantile(Xin[L['m'], j], qq), 1., -1.)
        for j, v in absv.items():
            V[:, j] = v
        return V

    def evaluate(L, V, Xo_rank):
        c, off, keep, err, m, ans_eval = L['c'], L['off'], L['keep'], L['err'], L['m'], L['ans_eval']
        f = R12.fit_from_votes(c, Xo_rank, L['g'], V)
        k = np.add.reduceat(f['P'], off[:-1]); F = R12.flags(c, f, k)
        wa = E.per_answer_auc(c.err, f['rank'], off, L['wk']); wa[~ans_eval] = np.nan
        wp = E.per_answer_auc(c.err, f['P'], off, L['wk']); wp[~ans_eval] = np.nan
        st = (wa, E.counts_by_answer(c, F) * ans_eval[:, None])
        tk = np.add.reduceat((err & keep).astype(int), off[:-1]); kf = np.add.reduceat((F & keep).astype(int), off[:-1])
        ka = keep[off[:-1]] & ans_eval
        y = err[m]; ch = []
        for j in range(V.shape[1]):
            v = V[m, j] > 0; tpr = v[y].mean(); fpr = v[~y].mean()
            ch.append(dict(balacc=float(.5 * (tpr + 1 - fpr)), J=float(tpr - fpr), flag_rate=float(v.mean())))
        o = dict(**S8.point(c, st), within_auc_P=float(np.nanmean(wp)), prev_est=f['prev'], true_rate=float(y.mean()),
                 flags_over_errors=float(kf[ka].sum() / tk[ka].sum()), mae_k=float(np.abs(kf[ka] - tk[ka]).mean()),
                 zero_flag_answers=float((kf[ka] == 0).mean()), n_groups=int(f['VG'].shape[1]), cross_w=f['cross_w'],
                 vote_balacc_mean=float(np.mean([d['balacc'] for d in ch])), vote_J_mean=float(np.mean([d['J'] for d in ch])),
                 vote_flagrate_mean=float(np.mean([d['flag_rate'] for d in ch])), per_channel=ch)
        return o, st

    plugin = {}
    donor_of = {'prmbench|R1': 'socratic|R0', 'prmbench|R0': 'socratic|R0', 'socratic|R0': 'prmbench|R0'}
    donor2 = {'socratic|R0': 'prmbench|R1'}
    for key, L in cells.items():
        t = time.time(); bench, prm, rep = key.split('|')
        c = L['c']; Xo = L['Xo']; absv = {j: np.where(L['ab'][j], 1., -1.) for j in L['ab']}
        cols = [j for j in range(Xo.shape[1]) if j not in L['ab']]
        res, st = {}, {}
        res['C10_0'], st['C10_0'] = evaluate(L, L['Vgap'], Xo)
        ref = C12RES[key]['C10_0']['gap_prmscore']
        assert abs(res['C10_0']['gap_prmscore'] - ref) < 1e-6, f'parity {key} {res["C10_0"]["gap_prmscore"]} vs {ref}'
        th, q = fit_thr(L, Xo, cols)
        res['Y_in'], st['Y_in'] = evaluate(L, votes_thr(L, Xo, th, absv), Xo)          # SUPERVISED CEILING
        th_p, _ = fit_thr(L, Xo, list(range(Xo.shape[1])))
        res['Y_in_p'], st['Y_in_p'] = evaluate(L, votes_thr(L, Xo, th_p, {}), Xo)       # SUPERVISED CEILING, PRM p too
        res['_thr_in'] = {L['names'][j]: [th[j], q[j]] for j in cols}
        thf, qf = fit_thr(L, Xo, cols, 'f1')
        res['F_in'], st['F_in'] = evaluate(L, votes_thr(L, Xo, thf, absv), Xo)          # SUPERVISED CEILING, F1-shaped
        res['_thrF_in'] = {L['names'][j]: [thf[j], qf[j]] for j in cols}
        if bench == 'prmbench' and rep == 'R1':
            Xg = Xo.copy(); Xg[:, 2:] = L['G'][:, 1:] * L['signs'][2:]
            thg, _ = fit_thr(L, Xg, cols)
            res['YG_in'], st['YG_in'] = evaluate(L, votes_thr(L, Xg, thg, absv), Xo)    # SUPERVISED CEILING, global values
        for tag, dmap in (('', donor_of), ('2', donor2)):
            dk = dmap.get(f'{bench}|{rep}')
            if dk is None:
                continue
            D = cells[f'{dk.split("|")[0]}|{prm}|{dk.split("|")[1]}']
            thd, qd = fit_thr(D, D['Xo'], cols)                                          # DONOR labels, same PRM
            res[f'Y_don{tag}'], st[f'Y_don{tag}'] = evaluate(L, votes_thr(L, Xo, thd, absv), Xo)
            res[f'Yq_don{tag}'], st[f'Yq_don{tag}'] = evaluate(L, votes_q(L, Xo, qd, absv), Xo)
            thdf, qdf = fit_thr(D, D['Xo'], cols, 'f1')
            res[f'F_don{tag}'], st[f'F_don{tag}'] = evaluate(L, votes_thr(L, Xo, thdf, absv), Xo)
            res[f'Fq_don{tag}'], st[f'Fq_don{tag}'] = evaluate(L, votes_q(L, Xo, qdf, absv), Xo)
            res[f'_don{tag}'] = dict(donor=dk, sign_disagree=[L['names'][j] for j in cols if D['signs'][j] != L['signs'][j]],
                                     thr={L['names'][j]: [thd[j], qd[j]] for j in cols})
        Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
        for a in list(st):
            if a != 'C10_0':
                res[a]['minus_C10_0'] = S8.boot(c, st[a], st['C10_0'], Wa)
        plugin[key] = res
        print(f'{key} plugin {time.time() - t:.0f}s', flush=True)
        for a, o in res.items():
            if a.startswith('_'):
                continue
            d = o.get('minus_C10_0', {}).get('official')
            print(f"   {a:8s} PRMS {o['gap_prmscore']:6.2f} wAUC {o['within_auc']:.4f} wAUC_P {o['within_auc_P']:.4f} prev {o['prev_est']:.3f}"
                  f"/{o['true_rate']:.3f} fl/err {o['flags_over_errors']:.2f} mae {o['mae_k']:.2f} voteBA {o['vote_balacc_mean']:.3f}"
                  f" vflag {o['vote_flagrate_mean']:.3f}" + (f"  d {d['delta']:+.2f} [{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}]" if d else ''), flush=True)
    (HERE / f'PLUGIN{sfx}.json').write_text(json.dumps(plugin, default=float))
    print(f'done {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
