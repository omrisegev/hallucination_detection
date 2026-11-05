"""Threshold study B: label-free per-channel vote rules plugged into C10 (ONE change: the member vote rule).

Unchanged vs C10_0 (orientation_c10/run.py:method_c10, flip=True): L-SML score s, partition g, C10 orientation
(incl. rank-one group flips), raw PRM vote p > .5 (column 1), majority with AND tie, cross-group spectral fit
(Jaffe 2015), ranking sum_k w_k xbar_k, k_a = round(sum P), min k = 0. Only the votes of columns 0, 2..17 change.
Every rule sees only the cell's own unlabelled values. Labels are used in `lab_*` diagnostics and scores only.

python run.py [bench prm rep] [--prune]  -> cells/<bench>_<prm>_<rep>.json, printed log
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
RR = HERE.parents[1]
sys.path.insert(0, str(RR)); sys.path.insert(0, str(RR / 'global_votes_c12')); sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location('rr_c12_run', RR / 'global_votes_c12/run.py')
R12 = importlib.util.module_from_spec(_spec); sys.modules['rr_c12_run'] = R12; _spec.loader.exec_module(R12)
import rules as RU  # noqa: E402

C, W, R10 = R12.C, R12.W, R12.R10
E, S8, M, SC = C.E, C.S8, C.M, C.SC
TAUS = (.3, .5, .7)
RATE_GRID = (.02, .05, .08, .10, .12, .15, .18, .22, .26, .30, .35, .40, .50)
FP_STARTS = (.05, .25, .5)
ALPHAS = (.01, .05, .10, .20, .35, .50)
ALPHA_MAIN = .05                       # declared before any run
OUT = HERE / 'cells'


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12); return np.log(p / (1 - p))


class Cell:
    def __init__(self, bench, prm, rep, X_override=None, G16_override=None):
        """X_override / G16_override (Step 506): run the same rules on a changed input matrix; default = unchanged."""
        self.bench, self.prm, self.rep = bench, prm, rep
        c, ans_eval, X, ab, wk = W.load(bench, prm, rep)
        if X_override is not None:
            X = X_override
        self.c, self.ans_eval, self.X, self.ab, self.wk, self.off = c, ans_eval, X, ab, wk, c.off
        self.keep, self.err = c.keep.astype(bool), c.err.astype(bool)
        off = c.off; self.n = np.diff(off); self.aid = np.repeat(np.arange(len(off) - 1), self.n)
        self.tk = np.add.reduceat((self.err & self.keep).astype(int), off[:-1]); self.ka = self.keep[off[:-1]] & ans_eval
        self.lmask = self.keep & ans_eval[self.aid]
        s, g, Xo, Vgap = R12.c10_state(c, X, ab)
        self.s, self.g, self.Xo, self.Vgap = s, g, Xo, Vgap
        self.free = [j for j in range(X.shape[1]) if j not in ab]
        # exact GAP input per column (C4 orientation of X; standardized Xo for columns flipped by the group fit)
        s4 = np.array([1. if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -1. for j in range(X.shape[1])])
        sg = np.sign([np.corrcoef(Xo[:, j], X[:, j])[0, 1] for j in range(X.shape[1])])
        self.flipped = [j for j in range(X.shape[1]) if s4[j] != sg[j]]
        self.gap_in = np.column_stack([Xo[:, j] if j in self.flipped else s4[j] * X[:, j] for j in range(X.shape[1])])
        self.Z = np.column_stack([RU.answer_z(self.gap_in[:, j], off) for j in range(X.shape[1])])
        self.inputs = {'A': Xo}
        if bench == 'prmbench':
            G16 = C.Cell(prm).G16 if G16_override is None else G16_override
            Xg = Xo.copy(); Xg[:, 2:] = G16 * sg[2:]; self.inputs['G'] = Xg
        self.groups = [np.flatnonzero(g == k) for k in np.unique(g[g >= 0])]
        Wb, inv, _ = E.boot_weights(c); self.Wa = Wb[:, inv]

    # ---------------------------------------------------------------- C10 layer on given member votes
    def fit(self, V):
        VG, XG, ag = [], [], None
        for idx in self.groups:
            if 0 in idx: ag = len(VG)
            VG.append(np.where(V[:, idx].mean(1) > 0, 1., -1.)); xs = self.Xo[:, idx].mean(1); XG.append((xs - xs.mean()) / xs.std())
        VG, XG = np.column_stack(VG), np.column_stack(XG)
        sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
        P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
        return dict(rank=XG @ W.lw(sp['psi'], sp['eta']), P=P, pi=pi, prev=float(sp['prevalence']), VG=VG, ag=ag, sp=sp)

    def with_abs(self, V):
        V = V.copy()
        for j in self.ab:
            V[:, j] = self.Vgap[:, j]
        return V

    def st(self, score, F):
        wa = E.per_answer_auc(self.c.err, score, self.off, self.wk); wa[~self.ans_eval] = np.nan
        return wa, E.counts_by_answer(self.c, F) * self.ans_eval[:, None]

    def lab_vote(self, v):
        v = v[self.lmask] > 0; e = self.err[self.lmask]
        tpr, fpr = float(v[e].mean()), float(v[~e].mean())
        return dict(rate=float(v.mean()), tpr=tpr, fpr=fpr, J=tpr - fpr, BA=(tpr + 1 - fpr) / 2)

    def evaluate(self, V, full=False, ref=None):
        """Label-free fit summary always; labelled metrics (PRMScore etc.) always; full=True adds per-channel and
        group details and the paired bootstrap against ref (C10_0 state)."""
        f = self.fit(V); off = self.off
        F = E.topk_flags(f['rank'], off, np.rint(np.add.reduceat(f['P'], off[:-1])).astype(int))
        stt = self.st(f['rank'], F); pt = S8.point(self.c, stt)
        kf = np.add.reduceat((F & self.keep).astype(int), off[:-1]); ka, tk = self.ka, self.tk
        sp = f['sp']
        o = dict(prev=f['prev'], mem_rate=float((V[:, self.free] > 0).mean()), grp_rate=float((f['VG'] > 0).mean()),
                 grp_rates=np.round((f['VG'] > 0).mean(0), 4).tolist(), flag_rate=float(F.mean()),
                 psi=np.round(sp['psi'], 3).tolist(), eta=np.round(sp['eta'], 3).tolist(),
                 cross_w=np.round(W.lw(sp['psi'], sp['eta']), 3).tolist(),
                 prmscore=pt['gap_prmscore'], wauc_rank=pt['within_auc'],
                 fl_err=float(kf[ka].sum() / tk[ka].sum()), mae_k=float(np.abs(kf[ka] - tk[ka]).mean()),
                 rho_k=float(spearmanr(kf[ka], tk[ka]).statistic), zero_flag=float((kf[ka] == 0).mean()))
        if full:
            o['wauc_P'] = float(np.nanmean(self.st(f['P'], F)[0]))
            o['mem'] = {int(j): dict(rate=float((V[:, j] > 0).mean()), **{f'lab_{k}': v for k, v in self.lab_vote(V[:, j]).items()})
                        for j in self.free}
            o['mem_J_mean'] = float(np.mean([o['mem'][j]['lab_J'] for j in o['mem']]))
            o['grp_lab'] = [self.lab_vote(f['VG'][:, k]) for k in range(f['VG'].shape[1])]
            o['grp_J_mean'] = float(np.mean([d['J'] for d in o['grp_lab']]))
            o['grp_fitted_BA'] = np.round(sp['bal_acc'], 3).tolist()
            if ref is not None:
                b = S8.boot(self.c, stt, ref, self.Wa)
                o['minus_C10'] = b['official']; o['minus_C10_auc'] = b['auc']
            o['_stt'] = stt
        return o, f


# -------------------------------------------------------------------- rules
def r_gmm(cl, Xin, tied):
    fits = {j: RU.gmm2(Xin[:, j], tied=tied) for j in cl.free}
    diag = {int(j): dict(w_hi=float(b['pi'][1]), mu=np.round(b['mu'], 3).tolist(), sd=np.round(b['sd'], 3).tolist(),
                         starts_w_hi=[round(float(a['pi'][1]), 4) for a in allf],
                         starts_ll=[round(a['ll'] - b['ll'], 2) for a in allf]) for j, (b, allf) in fits.items()}
    Vs = {}
    for tau in TAUS:
        V = cl.Vgap.copy()
        for j, (b, _) in fits.items():
            V[:, j] = RU.gmm_votes(Xin[:, j], b, tau)
        Vs[tau] = cl.with_abs(V)
    return Vs, diag


def r_otsu_valley(cl, Xin):
    Vo, Vv = cl.Vgap.copy(), cl.Vgap.copy(); bim = []
    for j in cl.free:
        t = RU.otsu_threshold(Xin[:, j]); Vo[:, j] = np.where(Xin[:, j] > t, 1., -1.)
        tv = RU.valley_threshold(Xin[:, j])
        if tv is not None:
            bim.append(int(j)); Vv[:, j] = np.where(Xin[:, j] > tv, 1., -1.)
        else:
            Vv[:, j] = Vo[:, j]
    return cl.with_abs(Vo), cl.with_abs(Vv), bim


def v_quant(cl, Xin, r):
    V = cl.Vgap.copy()
    for j in cl.free:
        V[:, j] = RU.quantile_votes(Xin[:, j], r)
    return cl.with_abs(V)


def v_frac(cl, r):
    V = cl.Vgap.copy(); k = RU.answer_fraction_k(cl.off, r)
    for j in cl.free:
        V[:, j] = np.where(E.topk_flags(cl.Z[:, j], cl.off, k), 1., -1.)
    return cl.with_abs(V)


def fixed_point(cl, vote_fn):
    grid = {r: cl.fit(vote_fn(r))['prev'] for r in RATE_GRID}
    rs = np.array(RATE_GRID); pv = np.array([grid[r] for r in RATE_GRID])
    slope = float(np.polyfit(rs, pv, 1)[0])
    runs = []
    for r0 in FP_STARTS:
        r, traj = r0, []
        for it in range(40):
            p = cl.fit(vote_fn(r))['prev']; traj.append((round(r, 4), round(p, 4)))
            rn = float(np.clip(p, .005, .7))
            if abs(rn - r) < 5e-4:
                break
            r = rn
        runs.append(dict(start=r0, final_rate=r, final_prev=p, iters=it + 1, converged=abs(rn - r) < 5e-4, traj=traj[:8] + traj[-2:]))
    return dict(grid={str(k): v for k, v in grid.items()}, slope=slope, runs=runs)


def youden_em(cl, Xin, V0, iters=25):
    order = {j: np.argsort(-Xin[:, j], kind='stable') for j in cl.free}
    V = cl.with_abs(V0); hist = []
    for it in range(iters):
        f = cl.fit(V); sp = f['sp']
        psi, eta = np.clip(sp['psi'], 1e-4, 1 - 1e-4), np.clip(sp['eta'], 1e-4, 1 - 1e-4)
        T = np.where(f['VG'] > 0, np.log(psi / (1 - eta)), np.log((1 - psi) / eta))
        L = logit(f['pi']) + T.sum(1)
        Vn = V.copy(); Js = {}
        for k, idx in enumerate(cl.groups):
            Pk = 1 / (1 + np.exp(-(L - T[:, k])))                      # leave-own-group-out posterior
            for j in idx:
                if j in cl.ab:
                    continue
                o = order[j]; xs = Xin[o, j]; P = np.cumsum(Pk[o]); Q = np.cumsum(1 - Pk[o])
                J = P / P[-1] - Q / Q[-1]; valid = np.r_[xs[:-1] > xs[1:], True]
                i = int(np.argmax(np.where(valid, J, -np.inf)))
                Vn[:, j] = np.where(Xin[:, j] >= xs[i], 1., -1.); Js[int(j)] = float(J[i])
        ch = float((Vn != V).mean()); hist.append(dict(prev=round(f['prev'], 4), mem_rate=round(float((V[:, cl.free] > 0).mean()), 4), changed=ch))
        V = Vn
        if ch == 0:
            break
    return V, dict(iters=it + 1, converged=hist[-1]['changed'] == 0, hist=hist[:6] + hist[-2:], fitted_J=Js)


def v_gap(cl, cap=True, crit=None):
    V = cl.Vgap.copy(); Gs = {}
    for j in cl.free:
        k, G = RU.gap_k(cl.Z[:, j], cl.off, cap=cap, crit=None if crit is None else crit[j])
        V[:, j] = np.where(E.topk_flags(cl.Z[:, j], cl.off, k), 1., -1.)
    return cl.with_abs(V)


# -------------------------------------------------------------------- run
def strip(o):
    return {k: v for k, v in o.items() if not k.startswith('_')}


def run(bench, prm, rep, cl=None, out_path=None):
    t0 = time.time(); cl = Cell(bench, prm, rep) if cl is None else cl
    R = dict(_label=dict(true_prev=float(cl.err[cl.keep].mean())))
    Vg = v_gap(cl)
    assert np.array_equal(Vg, cl.Vgap), 'GAP parity (rules.gap_k vs C10 votes)'
    ref, f10 = cl.evaluate(cl.Vgap, full=True)
    ref10 = R10.method_c10(cl.c, cl.X, cl.ab, flip=True)
    assert np.array_equal(f10['rank'], ref10['rank']), 'C10 rank parity'
    stt10 = ref['_stt']
    R['C10_0'] = strip(ref); main = {}
    print(f'{bench} {prm} {rep} load {time.time() - t0:.0f}s true {R["_label"]["true_prev"]:.3f} C10 prev {ref["prev"]:.3f}'
          f' PRMS {ref["prmscore"]:.2f} wAUC {ref["wauc_rank"]:.3f} flipped {cl.flipped}', flush=True)

    def add(name, V, extra=None):
        o, _ = cl.evaluate(V, full=True, ref=stt10); o = strip(o)
        if extra: o.update(extra)
        R[name] = o; main[name] = o
        print(f"  {name:14s} prev {o['prev']:.3f} mem {o['mem_rate']:.3f} grp {o['grp_rate']:.3f} | PRMS {o['prmscore']:.2f}"
              f" ({o['minus_C10']['delta']:+.2f} {np.round(o['minus_C10']['ci'], 2)}) wAUC {o['wauc_rank']:.3f} wAUC_P {o['wauc_P']:.3f}"
              f" fl/err {o['fl_err']:.2f} mae {o['mae_k']:.2f} memJ {o['mem_J_mean']:.3f} grpJ {o['grp_J_mean']:.3f}", flush=True)

    for key, Xin in cl.inputs.items():
        for tied, nm in ((False, 'GMM'), (True, 'GMMT')):
            Vs, diag = r_gmm(cl, Xin, tied)
            curve = {str(t): strip(cl.evaluate(Vs[t])[0]) for t in TAUS if t != .5}
            add(f'{nm}_{key}', Vs[.5], dict(per_channel_fit=diag, tau_curve=curve))
            print('     tau curve', {t: (round(v['prev'], 3), round(v['mem_rate'], 3), round(v['prmscore'], 2)) for t, v in curve.items()}, flush=True)
        Vo, Vv, bim = r_otsu_valley(cl, Xin)
        add(f'OTSU_{key}', Vo); add(f'VALLEY_{key}', Vv, dict(bimodal_cols=bim))
        fp = fixed_point(cl, lambda r: v_quant(cl, Xin, r))
        print(f"     FPQ_{key} slope {fp['slope']:.3f}", [(d['start'], round(d['final_rate'], 3), d['iters'], d['converged']) for d in fp['runs']], flush=True)
        for d in fp['runs']:
            add(f"FPQ_{key}@{d['start']}", v_quant(cl, Xin, d['final_rate']), dict(fixed_point=d, slope=fp['slope'], grid=fp['grid']))
        for st_name, V0 in (('gap', cl.Vgap), ('r.5', v_quant(cl, Xin, .5)), ('r.1', v_quant(cl, Xin, .1))):
            V, h = youden_em(cl, Xin, V0)
            add(f'YJ_{key}@{st_name}', V, dict(em=h))
    fp = fixed_point(cl, lambda r: v_frac(cl, r))
    print(f"     FPA slope {fp['slope']:.3f}", [(d['start'], round(d['final_rate'], 3), d['iters'], d['converged']) for d in fp['runs']], flush=True)
    for d in fp['runs']:
        add(f"FPA@{d['start']}", v_frac(cl, d['final_rate']), dict(fixed_point=d, slope=fp['slope'], grid=fp['grid']))
    add('GAPNC', v_gap(cl, cap=False))
    crit = {j: RU.gap_null(cl.Xo[:, j], cl.n, ALPHAS, seed=1000 + j) for j in cl.free}
    curve = {}
    for a in ALPHAS:
        Va = v_gap(cl, crit={j: crit[j][a] for j in cl.free})
        if a == ALPHA_MAIN:
            add('GAPSIG', Va, dict(alpha=a))
        curve[str(a)] = strip(cl.evaluate(Va)[0])
    R['GAPSIG']['alpha_curve'] = curve
    print('     alpha curve', {a: (round(v['prev'], 3), round(v['mem_rate'], 3), round(v['prmscore'], 2)) for a, v in curve.items()}, flush=True)
    # amendment after the Qwen-7B prune cell: the pooled-value null was degenerate there (mem rate .019 at alpha .05);
    # a parameter-free Gaussian null for the per-answer-standardized values is the declared alternative.
    critn = RU.gap_null(None, cl.n, ALPHAS, seed=999)
    curve = {}
    for a in ALPHAS:
        Va = v_gap(cl, crit={j: critn[a] for j in cl.free})
        if a == ALPHA_MAIN:
            add('GAPSIG_N', Va, dict(alpha=a))
        curve[str(a)] = strip(cl.evaluate(Va)[0])
    R['GAPSIG_N']['alpha_curve'] = curve
    print('     alpha curve N', {a: (round(v['prev'], 3), round(v['mem_rate'], 3), round(v['prmscore'], 2)) for a, v in curve.items()}, flush=True)
    R['_time_s'] = time.time() - t0
    OUT.mkdir(exist_ok=True)
    (out_path or OUT / f'{bench}_{prm}_{rep}.json').write_text(json.dumps(R, indent=1, default=float))
    print(f'  done {time.time() - t0:.0f}s', flush=True)


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    for b, p, rep in cells:
        run(b, p, rep)


if __name__ == '__main__':
    main()
