"""LABEL-FREE exploration 2: scan threshold families on the frozen pseudo-benchmark.
For each family: in-sample pseudo-metric max, 2-fold cross-fitted pseudo-metric (parent question-group halves; fit on
one half, score the other), chosen parameters, and the real (unlabeled) 0-flag share. No gold label is read."""
import sys, pickle, json, time, itertools, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP2')
import p2lib as P
import fam as F

G = P.GRID
G2 = np.round(np.arange(0, 1.0001, .02), 2)


def mk(X):
    Q, R = X['Q'], X['R']
    na = len(Q['off']) - 1
    Dq = dict(off=Q['off'], f=Q['f'], sg=Q['sg'], m=Q['m'], sub=Q['sub'], n=Q['npar'], own=Q['plen'],
              rel=Q['rel_full'], pos=Q['pos'], cstep=np.repeat(Q['kerr'] < 0, np.diff(Q['off'])))
    Dr = dict(off=R['off'], f=R['f'], sg=R['sg'], m=R['m'], sub=R['sub'], n=R['n'], own=R['n'], rel=R['rel'], pos=R['pos'],
              cstep=np.ones(len(R['sg']), bool))
    return Dq, Dr


def step_of(D, per_answer):
    return np.repeat(per_answer, np.diff(D['off']))


# ------------------------------------------------------------------ families: fit(E, Dq, amask) -> params; apply(D, params) -> flags
def ref_mask(Dq, amask):
    return Dq['f'] & Dq['cstep'] & step_of(Dq, amask)


def scan(E, Dq, amask, make_flags, grid):
    cv = np.array([E.metric(make_flags(b), amask) for b in grid])
    return P.argmax_largest(cv, grid), float(cv.max()), cv


class Global:
    name = 'global'
    def fit(self, E, Dq, amask):
        ref = Dq['sg'][ref_mask(Dq, amask)]
        b, mx, _ = scan(E, Dq, amask, lambda b: F.rule_global(Dq, P.qtau(ref, b)), G)
        return dict(beta=b, tau=P.qtau(ref, b))
    def apply(self, D, p):
        return F.rule_global(D, p['tau'])


class Hyst:
    name = 'hysteresis'
    def fit(self, E, Dq, amask):
        ref = Dq['sg'][ref_mask(Dq, amask)]; best = (-1, None)
        for bh in G2:
            th = P.qtau(ref, bh)
            for bl in G2[G2 >= bh]:
                v = E.metric(F.rule_hysteresis(Dq, th, P.qtau(ref, bl)), amask)
                if v > best[0] + 1e-12 or (abs(v - best[0]) <= 1e-12 and (bh, bl) > best[1]): best = (v, (bh, bl))
        bh, bl = best[1]
        return dict(b_hi=bh, b_lo=bl, tau_hi=P.qtau(ref, bh), tau_lo=P.qtau(ref, bl))
    def apply(self, D, p):
        return F.rule_hysteresis(D, p['tau_hi'], p['tau_lo'])


class Sidak:
    """Per-answer flag level p_a = 1 - (1 - A)^(c_a^-gamma); c_a = #GAP candidates (key 'm') or n / median(n) ('n')."""
    def __init__(self, gammas=(0, .5, 1., 1.5, 2.), key='m'):
        self.gammas, self.key = gammas, key; self.name = f'sidak_{key}'
    def cnt(self, D):
        return np.maximum(D[self.key], 1).astype(float)
    def taus(self, ref, A, g, c):
        p = 1 - (1 - A) ** (c ** (-g)) if A < 1 else np.ones_like(c)
        out = np.where(p >= 1, -np.inf, np.where(p <= 0, ref.max(), np.quantile(ref, np.clip(1 - p, 0, 1))))
        return out
    def fit(self, E, Dq, amask):
        ref = Dq['sg'][ref_mask(Dq, amask)]; c = self.cnt(Dq); best = (-1, None)
        uc, inv = np.unique(c, return_inverse=True)
        for g in self.gammas:
            for A in G:
                ta = self.taus(ref, A, g, uc)[inv]
                v = E.metric(F.rule_step_tau(Dq, step_of(Dq, ta)), amask)
                if v > best[0] + 1e-12 or (abs(v - best[0]) <= 1e-12 and A > best[1][1] and g == best[1][0]): best = (v, (g, A))
        g, A = best[1]
        return dict(gamma=g, A=A, ref=np.sort(ref))
    def apply(self, D, p):
        c = self.cnt(D); uc, inv = np.unique(c, return_inverse=True)
        return F.rule_step_tau(D, step_of(D, self.taus(p['ref'], p['A'], p['gamma'], uc)[inv]))


class Strat:
    """Answer strata (key: 'sub' for PB subset, or length quintile of key 'n' (parent length) / 'own').
    shared=True: per-stratum reference quantile with ONE beta; shared=False: free per-stratum beta (coordinate ascent
    of the pooled pseudo-metric, 3 sweeps, start = shared beta)."""
    def __init__(self, key, shared, edges=None):
        self.key, self.shared, self.edges = key, shared, edges
        self.name = f'strat_{key}_{"shared" if shared else "free"}'
    def lab(self, D):
        if self.key == 'sub': return D['sub']
        return np.searchsorted(self.edges, D[self.key])
    def fit(self, E, Dq, amask):
        lab = self.lab(Dq); levels, code = np.unique(lab, return_inverse=True); rm = ref_mask(Dq, amask); ls = step_of(Dq, lab)
        refs = {s: Dq['sg'][rm & (ls == s)] for s in levels}
        def taus(betas):
            return np.array([P.qtau(refs[s], betas[s]) for s in levels])[code]
        b0, _, _ = scan(E, Dq, amask, lambda b: F.rule_step_tau(Dq, step_of(Dq, taus({s: b for s in levels}))), G)
        betas = {s: b0 for s in levels}
        if not self.shared:
            for sweep in range(3):
                for s in levels:
                    def mf(b, s=s):
                        bb = dict(betas); bb[s] = b
                        return F.rule_step_tau(Dq, step_of(Dq, taus(bb)))
                    betas[s], _, _ = scan(E, Dq, amask, mf, G)
        return dict(betas=betas, taus={s: P.qtau(refs[s], betas[s]) for s in levels})
    def apply(self, D, p):
        lab = self.lab(D); levels, code = np.unique(lab, return_inverse=True)
        return F.rule_step_tau(D, step_of(D, np.array([p['taus'].get(s, np.nan) for s in levels])[code]))


class PosQuant:
    """Step strata by position: per-bin reference quantile, ONE beta (or free per-bin betas).
    mode 'rel': 5 bins of relative position in the full answer; 'first': step 0 vs the rest."""
    def __init__(self, mode, shared=True):
        self.mode, self.shared = mode, shared; self.name = f'pos_{mode}_{"shared" if shared else "free"}'
    def lab(self, D):
        if self.mode == 'rel': return np.searchsorted(np.array([.2, .4, .6, .8]), D['rel'])
        return (D['pos'] > 0).astype(int)
    def fit(self, E, Dq, amask):
        ls = self.lab(Dq); rm = ref_mask(Dq, amask); levels = np.unique(ls)
        refs = {s: Dq['sg'][rm & (ls == s)] for s in levels}
        def tstep(betas):
            t = np.zeros(len(ls))
            for s in levels: t[ls == s] = P.qtau(refs[s], betas[s])
            return t
        b0, _, _ = scan(E, Dq, amask, lambda b: F.rule_step_tau(Dq, tstep({s: b for s in levels})), G)
        betas = {s: b0 for s in levels}
        if not self.shared:
            for sweep in range(3):
                for s in levels:
                    def mf(b, s=s):
                        bb = dict(betas); bb[s] = b
                        return F.rule_step_tau(Dq, tstep(bb))
                    betas[s], _, _ = scan(E, Dq, amask, mf, G)
        return dict(betas=betas, taus={int(s): P.qtau(refs[s], betas[s]) for s in levels})
    def apply(self, D, p):
        ls = self.lab(D); lv, code = np.unique(ls, return_inverse=True); t = np.array([p['taus'][int(s)] for s in lv])[code]
        return F.rule_step_tau(D, t)


class Detrend:
    """sg' = sg - lam * d(bin of relative position), d = median real-pool sg at GAP-flagged steps per bin minus the
    overall median (label-free, from the unlabeled real dev pool); then one global beta on the pseudo reference of sg'."""
    def __init__(self, d, lams=(0, .25, .5, .75, 1.)):
        self.d, self.lams = d, lams; self.name = 'detrend_rel'
    def adj(self, D, lam):
        return D['sg'] - lam * self.d[np.searchsorted(np.array([.2, .4, .6, .8]), D['rel'])]
    def fit(self, E, Dq, amask):
        best = (-1, None)
        for lam in self.lams:
            s2 = self.adj(Dq, lam); ref = s2[ref_mask(Dq, amask)]
            for b in G:
                v = E.metric(Dq['f'] & (s2 > P.qtau(ref, b)), amask)
                if v > best[0] + 1e-12: best = (v, (lam, b, P.qtau(ref, b)))
        lam, b, t = best[1]
        return dict(lam=lam, beta=b, tau=t)
    def apply(self, D, p):
        return D['f'] & (self.adj(D, p['lam']) > p['tau'])


def main():
    t0 = time.time(); RES = {}
    for bench in ('processbench', 'prmbench'):
        X = pickle.load(open(f'{P.OUT}/DATA_{bench}.pkl', 'rb')); Q, R = X['Q'], X['R']
        Dq, Dr = mk(X); E = F.Pseudo(Q, bench)
        edges = np.quantile(R['n'], [.2, .4, .6, .8])
        # label-free position profile from the unlabeled real pool (GAP-flagged steps)
        rb = np.searchsorted(np.array([.2, .4, .6, .8]), R['rel'])
        med = np.median(R['sg'][R['f']]); d = np.array([np.median(R['sg'][R['f'] & (rb == b)]) - med for b in range(5)])
        fams = [Global(), Hyst(), Sidak(key='m'), Strat('n', True, edges), Strat('n', False, edges),
                Strat('own', False, edges), PosQuant('rel', True), PosQuant('rel', False), PosQuant('first', False), Detrend(d)]
        if bench == 'processbench': fams[3:3] = [Strat('sub', True), Strat('sub', False)]
        # 2-fold cross-fit halves by the parent's question group
        grp = R['group'][Q['pj']]; hA = P.RA.halves(grp, 'agentP2-xfit')
        full = np.ones(E.na, bool); out = {}
        for fm in fams:
            p = fm.fit(E, Dq, full); v_in = E.metric(fm.apply(Dq, p), full)
            xf = []
            for h in (hA, ~hA):
                ph = fm.fit(E, Dq, h); xf.append(E.metric(fm.apply(Dq, ph), ~h))
            flR = fm.apply(Dr, p)
            pp = {k: (v if not isinstance(v, np.ndarray) else None) for k, v in p.items()}
            out[fm.name] = dict(params=P.RA.rnd(pp, 4), pseudo_in=v_in, pseudo_xfit=float(np.mean(xf)), xfit_halves=xf,
                                real_zero=P.zero_share(flR, R['off']), real_keep=float(flR.sum() / R['f'].sum()))
            if bench == 'processbench':
                op = F.any_by_answer(flR, R['off'])
                out[fm.name]['real_open_by_sub'] = {s: round(float(op[R['sub'] == s].mean()), 3) for s in P.L.SUBSETS}
            print(f'{bench:12s} {fm.name:22s} in {v_in:7.3f}  xfit {np.mean(xf):7.3f} ({xf[0]:.2f},{xf[1]:.2f})  real0 {out[fm.name]["real_zero"]:.3f} '
                  f'keep {out[fm.name]["real_keep"]:.3f}  {P.RA.rnd({k: v for k, v in pp.items() if v is not None}, 3)}  [{time.time() - t0:.0f}s]', flush=True)
        RES[bench] = out
    json.dump(P.RA.rnd(RES, 5), open(f'{P.OUT}/EXPLORE2.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
