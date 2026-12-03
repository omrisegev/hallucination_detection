"""agentP2 FROZEN-RULE generator (LABEL-FREE). Builds the agentS2 matched-prefix pseudo-benchmark (p2lib.build, checked
against agentS2/out/RULES_<bench>.npz), chooses every parameter of the three pre-declared variants on it, applies them to
the real dev answers, and writes out/RULES_P2_<bench>.npz + out/RULES_P2.json. No gold label is read: the label
attributes of the dev pool are deleted by p2lib.build before anything else runs.

Variants (identical procedure on both benchmarks):
  V1 SEL  selective stratified tau. Strata: PB subset (metadata) / PRMBench #steps quintile (real dev edges; pseudo pair
          placed by its PARENT's #steps; real answer by its own #steps). tau_g = Rule C tau (agentS2 procedure).
          tau_s* = argmax over TAUS of the pooled pseudo-metric with every other stratum at tau_g (ties -> smaller tau).
          Adopted iff the 90% parent-question-group bootstrap interval (200 draws) of tau_s* - tau_g excludes 0.
  V2 SDK  Sidak extreme-value step filter: answer with m GAP candidates keeps flag t iff sg_t > tau(m),
          tau(m) = (1 - p_m) quantile of the Rule C reference, p_m = 1 - (1 - A)^(1/m); A by max pseudo-metric.
  V3 SDG  Sidak answer gate + Rule C location: open iff some GAP flag has sg > tau(m) (as V2), then keep the GAP flags
          with sg > tau_C (Rule C tau); A by max pseudo-metric.
"""
import sys, json, time, hashlib, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP2')
import p2lib as P
import fam as F

TAUS = np.round(np.arange(-.5, 4.5001, .05), 2)
DRAWS, SEED, SALT = 200, 20261122, 'agentP2-xfit'


def rep(x, off):
    return np.repeat(x, np.diff(off))


# ------------------------------------------------------------------ data views (pseudo and real) with the same keys
def views(X):
    Q, R = X['Q'], X['R']
    Dq = dict(off=Q['off'], f=Q['f'], sg=Q['sg'], m=Q['m'], cstep=rep(Q['kerr'] < 0, Q['off']))
    Dr = dict(off=R['off'], f=R['f'], sg=R['sg'], m=R['m'], cstep=np.ones(len(R['sg']), bool))
    return Dq, Dr


def weighted_metric(E, fl, w):
    """agentS2 pseudo-metric with answer weights w (w = 1: identical to E.metric)."""
    pred = E.predict(fl)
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


def rule_c_tau(E, Dq, w):
    """agentS2 Rule C: tau = (1 - beta) quantile of sg at GAP-flagged pseudo-clean steps (weighted by w), beta on GRID
    by max pseudo-metric, ties -> largest beta."""
    ws = rep(w, Dq['off']); m = Dq['f'] & Dq['cstep']
    ref = np.repeat(Dq['sg'][m], ws[m].astype(int))
    cv = np.array([weighted_metric(E, Dq['f'] & (Dq['sg'] > P.qtau(ref, b)), w) for b in P.GRID])
    b = P.argmax_largest(cv, P.GRID)
    return P.qtau(ref, b), b, ref


# ------------------------------------------------------------------ V1 SEL
def v1_fit(E, Dq, lab_q, grp_q):
    levels = np.unique(lab_q); ls = rep(lab_q, Dq['off'])
    def fit(w):
        tg, bg, _ = rule_c_tau(E, Dq, w); out = {'_g': tg, '_b': bg}
        for s in levels:
            ins = ls == s
            vals = np.array([weighted_metric(E, Dq['f'] & (Dq['sg'] > np.where(ins, t, tg)), w) for t in TAUS])
            out[s] = float(TAUS[np.flatnonzero(vals >= vals.max() - 1e-12)].min())
        return out
    pt = fit(np.ones(E.na))
    ug, gi = np.unique(grp_q[:E.np], return_inverse=True); rng = np.random.default_rng(SEED)
    diffs = {s: [] for s in levels}
    for d in range(DRAWS):
        cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(float)
        b = fit(np.r_[cnt[gi], cnt[gi]])
        for s in levels: diffs[s].append(b[s] - b['_g'])
    strata = {}
    for s in levels:
        q = np.quantile(diffs[s], [.05, .5, .95]); adopt = bool(q[0] > 0 or q[2] < 0)
        strata[str(s)] = dict(tau_point=pt[s], diff_q05_q50_q95=q.tolist(), adopt=adopt, tau=float(pt[s] if adopt else pt['_g']),
                              n_pairs=int((lab_q[:E.np] == s).sum()))
    return dict(tau_g=pt['_g'], beta_g=pt['_b'], strata=strata)


def v1_apply(D, lab, p):
    t = np.array([p['strata'][str(s)]['tau'] if str(s) in p['strata'] else p['tau_g'] for s in lab])
    return D['f'] & (D['sg'] > rep(t, D['off']))


# ------------------------------------------------------------------ V2 / V3 Sidak
def sidak_tau(ref, A, m):
    p = 1 - (1 - A) ** (1. / np.maximum(m, 1))
    return np.where(p >= 1, -np.inf, np.where(p <= 0, ref.max(), np.quantile(ref, np.clip(1 - p, 0, 1))))


def v2_apply(D, ref, A):
    return D['f'] & (D['sg'] > rep(sidak_tau(ref, A, D['m']), D['off']))


def v3_apply(D, ref, A, tau_c):
    op = F.any_by_answer(D['f'] & (D['sg'] > rep(sidak_tau(ref, A, D['m']), D['off'])), D['off'])
    return D['f'] & (D['sg'] > tau_c) & rep(op, D['off'])


def sidak_fit(E, Dq, w, kind):
    tau_c, beta_c, ref = rule_c_tau(E, Dq, w)
    if kind == 'V2':
        cv = np.array([weighted_metric(E, v2_apply(Dq, ref, A), w) for A in P.GRID])
    else:
        cv = np.array([weighted_metric(E, v3_apply(Dq, ref, A, tau_c), w) for A in P.GRID])
    A = P.argmax_largest(cv, P.GRID)
    return dict(A=A, tau_c=tau_c, beta_c=beta_c, ref=np.sort(ref), pseudo_curve=cv)


def change_vs(fl, ref_fl, off):
    a, b = F.any_by_answer(fl, off), F.any_by_answer(ref_fl, off)
    pa, pb = P.L.pb_predict(fl, off), P.L.pb_predict(ref_fl, off)
    return dict(zero_flag_share=P.zero_share(fl, off), keep_share_of_gap=None, newly_closed=int(np.sum(b & ~a)),
                newly_opened=int(np.sum(~b & a)), first_flag_changed=int(np.sum(pa != pb)), flags_changed=int(np.sum(fl != ref_fl)))


def sha(x):
    return hashlib.sha256(np.packbits(np.asarray(x, bool)).tobytes()).hexdigest()[:16]


def main():
    t0 = time.time(); OUTJ = {}
    for bench in ('processbench', 'prmbench'):
        X = P.build(bench); Q, R = X['Q'], X['R']; E = F.Pseudo(Q, bench); Dq, Dr = views(X)
        ones = np.ones(E.na)
        grp_q = R['group'][Q['pj']]
        # Rule C reproduction (reference)
        tau_c, beta_c, ref = rule_c_tau(E, Dq, ones)
        ruleC = Dr['f'] & (Dr['sg'] > tau_c)
        S2 = np.load(f'{P.WS}/agentS2/out/RULES_{bench}.npz'); assert np.array_equal(S2['flagsC'], ruleC)
        # V1 strata
        edges = np.quantile(R['n'], [.2, .4, .6, .8])
        if bench == 'processbench': lab_q, lab_r, sname = Q['sub'], R['sub'], 'PB subset (metadata)'
        else: lab_q, lab_r, sname = np.searchsorted(edges, Q['npar']), np.searchsorted(edges, R['n']), '#steps quintile'
        p1 = v1_fit(E, Dq, lab_q, grp_q); fl1 = v1_apply(Dr, lab_r, p1); fq1 = v1_apply(Dq, lab_q, p1)
        p2 = sidak_fit(E, Dq, ones, 'V2'); fl2 = v2_apply(Dr, p2['ref'], p2['A']); fq2 = v2_apply(Dq, p2['ref'], p2['A'])
        p3 = sidak_fit(E, Dq, ones, 'V3'); fl3 = v3_apply(Dr, p3['ref'], p3['A'], p3['tau_c']); fq3 = v3_apply(Dq, p3['ref'], p3['A'], p3['tau_c'])
        # label-free cross-fit of the pseudo-metric (parent question-group halves)
        hA = P.RA.halves(grp_q, SALT); xf = {}
        for nm in ('C', 'V2', 'V3'):
            vals = []
            for h in (hA, ~hA):
                w = h.astype(float)
                if nm == 'C':
                    t, _, _ = rule_c_tau(E, Dq, w); fl = Dq['f'] & (Dq['sg'] > t)
                else:
                    ph = sidak_fit(E, Dq, w, nm)
                    fl = v2_apply(Dq, ph['ref'], ph['A']) if nm == 'V2' else v3_apply(Dq, ph['ref'], ph['A'], ph['tau_c'])
                vals.append(E.metric(fl, ~h))
            xf[nm] = float(np.mean(vals))
        out = dict(rule_c=dict(tau=tau_c, beta=beta_c, pseudo=E.metric(Dq['f'] & (Dq['sg'] > tau_c)), pseudo_xfit=xf['C'],
                               zero_flag_share=P.zero_share(ruleC, R['off'])),
                   V1_SEL=dict(strata_by=sname, length_edges=edges.tolist() if bench == 'prmbench' else None, **p1,
                               pseudo=E.metric(fq1), real=change_vs(fl1, ruleC, R['off'])),
                   V2_SDK=dict(A=p2['A'], tau_by_m={int(m): float(sidak_tau(p2['ref'], p2['A'], np.array([m]))[0]) for m in range(1, 9)},
                               pseudo=E.metric(fq2), pseudo_xfit=xf['V2'], real=change_vs(fl2, ruleC, R['off'])),
                   V3_SDG=dict(A=p3['A'], tau_c=p3['tau_c'], tau_hi_by_m={int(m): float(sidak_tau(p3['ref'], p3['A'], np.array([m]))[0]) for m in range(1, 9)},
                               pseudo=E.metric(fq3), pseudo_xfit=xf['V3'], real=change_vs(fl3, ruleC, R['off'])))
        for k, fl in (('V1_SEL', fl1), ('V2_SDK', fl2), ('V3_SDG', fl3)):
            out[k]['real']['keep_share_of_gap'] = float(fl.sum() / R['f'].sum()); out[k]['flags_sha16'] = sha(fl)
        np.savez_compressed(f'{P.OUT}/RULES_P2_{bench}.npz', uids=R['uids'], V1_SEL=fl1, V2_SDK=fl2, V3_SDG=fl3, ruleC=ruleC)
        OUTJ[bench] = out
        print(bench, json.dumps(P.RA.rnd(out, 4)), f'[{time.time() - t0:.0f}s]', flush=True)
    OUTJ['seconds'] = time.time() - t0
    json.dump(P.RA.rnd(OUTJ, 5), open(f'{P.OUT}/RULES_P2.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
