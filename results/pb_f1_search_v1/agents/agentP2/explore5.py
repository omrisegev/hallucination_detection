"""LABEL-FREE exploration 5: candidate frozen procedures.
(1) Selective stratification: global tau = Rule C (agentS2 procedure); per stratum s, tau_s* = argmax over an absolute tau
    grid of the pooled pseudo-metric with every other stratum at the global tau; adopt tau_s* only if the parent-group
    bootstrap (200 draws) 90% interval of (tau_s* - tau_g*) excludes 0. Strata: PB subsets; length quintiles (both).
(2) Sidak extreme-value correction with a fixed exponent (gamma = 1) by m (#GAP candidates) and by n (#steps); level A by
    the pseudo-metric. Reports pseudo in-sample, 2-fold cross-fit, real 0-flag share and real open share by subset.
No gold label is read."""
import sys, pickle, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP2')
import p2lib as P
import fam as F
from explore2 import mk, Global, Sidak

TAUS = np.round(np.arange(-.5, 4.5001, .05), 2)


class WEval:
    """Weighted (bootstrap) pseudo metric for per-answer step-threshold rules, with flags cached per tau grid point."""
    def __init__(self, E, Q):
        self.E, self.Q = E, Q

    def metric(self, fl, w):
        E = self.E; pred = E.predict(fl)
        if E.bench == 'processbench':
            vals = []
            for s in P.L.SUBSETS:
                e = (E.sub == s) & E.isw; k = (E.sub == s) & ~E.isw
                we, wk = w[e], w[k]
                ea = 100 * np.sum(we * (pred[e] == E.kerr[e])) / we.sum(); ca = 100 * np.sum(wk * (pred[k] == -1)) / wk.sum()
                vals.append(2 * ea * ca / (ea + ca) if ea + ca else 0.)
            return float(np.mean(vals))
        C = P.L.counts_by_answer(E.err, fl, np.ones(len(fl), bool), E.off).astype(float)
        return float(P.L.official_from_counts((C * w[:, None]).sum(0)))


def selective(bench, Q, R, E, lab_q, lab_r, ref_beta_grid=P.GRID, draws=200, seed=20261122):
    """Returns dict with global tau, per-stratum point tau*, bootstrap diff quantiles, adopted taus, real flags."""
    W = WEval(E, Q); npair = Q['npair']
    grp = R['group'][Q['pj'][:npair]]; ug, gi = np.unique(grp, return_inverse=True); rng = np.random.default_rng(seed)
    levels = np.unique(lab_q)
    lab_step = np.repeat(lab_q, np.diff(Q['off'])); cstep = np.repeat(Q['kerr'] < 0, np.diff(Q['off']))
    def fit(w):
        # global tau: agentS2 procedure (beta grid on the weighted pseudo-clean flagged reference)
        wst = np.repeat(w, np.diff(Q['off']))
        refm = Q['f'] & cstep
        ref = np.repeat(Q['sg'][refm], wst[refm].astype(int))
        cv = np.array([W.metric(Q['f'] & (Q['sg'] > P.qtau(ref, b)), w) for b in ref_beta_grid])
        bg = P.argmax_largest(cv, ref_beta_grid); tg = P.qtau(ref, bg)
        out = {'_g': tg}
        for s in levels:
            ins = lab_step == s
            vals = np.array([W.metric(Q['f'] & (Q['sg'] > np.where(ins, t, tg)), w) for t in TAUS])
            out[s] = float(TAUS[np.flatnonzero(vals >= vals.max() - 1e-12)].min())   # ties -> more open (agentS2 convention)
        return out
    w0 = np.ones(E.na); pt = fit(w0)
    diffs = {s: [] for s in levels}
    for d in range(draws):
        cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(float)
        w = np.r_[cnt[gi], cnt[gi]]; b = fit(w)
        for s in levels: diffs[s].append(b[s] - b['_g'])
    res = dict(tau_g=pt['_g'], strata={})
    for s in levels:
        q = np.quantile(diffs[s], [.05, .5, .95])
        adopt = bool(q[0] > 0 or q[2] < 0)
        res['strata'][str(s)] = dict(tau_point=pt[s], diff_q05_50_95=q.tolist(), adopt=adopt, tau=(pt[s] if adopt else pt['_g']),
                                     n_pairs=int((lab_q[:npair] == s).sum()))
    return res


def apply_strata(D, lab, taus_by_level, tau_g):
    t = np.array([taus_by_level.get(str(s), tau_g) for s in lab])
    return D['f'] & (D['sg'] > np.repeat(t, np.diff(D['off'])))


def main():
    t0 = time.time(); RES = {}
    for bench in ('processbench', 'prmbench'):
        X = pickle.load(open(f'{P.OUT}/DATA_{bench}.pkl', 'rb')); Q, R = X['Q'], X['R']; E = F.Pseudo(Q, bench)
        Dq, Dr = mk(X); out = {}
        edges = np.quantile(R['n'], [.2, .4, .6, .8])
        strat_defs = {'length': (np.searchsorted(edges, Q['npar']), np.searchsorted(edges, R['n']))}
        if bench == 'processbench': strat_defs['subset'] = (Q['sub'], R['sub'])
        for name, (lq, lr) in strat_defs.items():
            sel = selective(bench, Q, R, E, lq, lr)
            taus = {k: v['tau'] for k, v in sel['strata'].items()}
            flq = apply_strata(Dq, lq, taus, sel['tau_g']); flr = apply_strata(Dr, lr, taus, sel['tau_g'])
            sel['pseudo_in'] = E.metric(flq); sel['real_zero'] = P.zero_share(flr, R['off'])
            sel['real_keep'] = float(flr.sum() / R['f'].sum())
            ruleC = R['f'] & (R['sg'] > sel['tau_g'])
            sel['real_answers_changed'] = int(np.sum(P.L.pb_predict(flr, R['off']) != P.L.pb_predict(ruleC, R['off'])))
            sel['real_flags_changed'] = int(np.sum(flr != ruleC))
            if bench == 'processbench':
                op = F.any_by_answer(flr, R['off']); sel['real_open_by_sub'] = {s: round(float(op[R['sub'] == s].mean()), 3) for s in P.L.SUBSETS}
            out[f'selective_{name}'] = sel
            print(bench, name, json.dumps(P.RA.rnd(sel, 3)), f'[{time.time() - t0:.0f}s]', flush=True)
        # Sidak with fixed gamma = 1 (by m and by n)
        grp = R['group'][Q['pj']]; hA = P.RA.halves(grp, 'agentP2-xfit'); full = np.ones(E.na, bool)
        for key in ('m', 'n_own'):
            fm = Sidak(gammas=(1.,), key='m' if key == 'm' else 'own')
            p = fm.fit(E, Dq, full); vin = E.metric(fm.apply(Dq, p), full)
            xf = [E.metric(fm.apply(Dq, fm.fit(E, Dq, h)), ~h) for h in (hA, ~hA)]
            flr = fm.apply(Dr, p)
            out[f'sidak1_{key}'] = dict(A=p['A'], pseudo_in=vin, pseudo_xfit=float(np.mean(xf)), real_zero=P.zero_share(flr, R['off']),
                                         real_keep=float(flr.sum() / R['f'].sum()))
            print(bench, f'sidak1_{key}', json.dumps(P.RA.rnd(out[f'sidak1_{key}'], 3)), flush=True)
        RES[bench] = out
    json.dump(P.RA.rnd(RES, 4), open(f'{P.OUT}/EXPLORE5.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
