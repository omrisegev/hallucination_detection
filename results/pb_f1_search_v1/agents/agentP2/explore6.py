"""LABEL-FREE exploration 6: extreme-value (Sidak, gamma = 1) correction used ONLY for the answer open/close decision
(hysteresis with tau_hi(m) from the correction and tau_lo = Rule C's global tau, i.e. Rule C's location inside opened
answers). A chosen by the pseudo-metric (agentS2 grid). Compared with the pure Sidak step filter (gamma = 1)."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP2')
import p2lib as P
import fam as F
from explore2 import mk


def sidak_tau(ref, A, m):
    p = 1 - (1 - A) ** (1. / np.maximum(m, 1))
    return np.where(p >= 1, -np.inf, np.where(p <= 0, ref.max(), np.quantile(ref, np.clip(1 - p, 0, 1))))


def gate_rule(D, ref, A, tau_lo):
    th = np.repeat(sidak_tau(ref, A, D['m']), np.diff(D['off']))
    op = F.any_by_answer(D['f'] & (D['sg'] > th), D['off'])
    return D['f'] & (D['sg'] > tau_lo) & np.repeat(op, np.diff(D['off']))


def pure_rule(D, ref, A):
    th = np.repeat(sidak_tau(ref, A, D['m']), np.diff(D['off']))
    return D['f'] & (D['sg'] > th)


def fit(E, Dq, amask, kind):
    ref = Dq['sg'][Dq['f'] & Dq['cstep'] & np.repeat(amask, np.diff(Dq['off']))]
    cvC = np.array([E.metric(F.rule_global(Dq, P.qtau(ref, b)), amask) for b in P.GRID])
    tau_lo = P.qtau(ref, P.argmax_largest(cvC))
    if kind == 'gate':
        cv = np.array([E.metric(gate_rule(Dq, ref, A, tau_lo), amask) for A in P.GRID])
    else:
        cv = np.array([E.metric(pure_rule(Dq, ref, A), amask) for A in P.GRID])
    A = P.argmax_largest(cv)
    return dict(A=A, tau_lo=tau_lo, ref=np.sort(ref), curve=cv)


def apply(D, p, kind):
    return gate_rule(D, p['ref'], p['A'], p['tau_lo']) if kind == 'gate' else pure_rule(D, p['ref'], p['A'])


def main():
    RES = {}
    for bench in ('processbench', 'prmbench'):
        X = pickle.load(open(f'{P.OUT}/DATA_{bench}.pkl', 'rb')); Q, R = X['Q'], X['R']; E = F.Pseudo(Q, bench)
        Dq, Dr = mk(X); full = np.ones(E.na, bool)
        grp = R['group'][Q['pj']]; hA = P.RA.halves(grp, 'agentP2-xfit')
        ruleC = R['f'] & (R['sg'] > {'processbench': 1.40236, 'prmbench': 2.03531}[bench])
        out = {}
        for kind in ('gate', 'pure'):
            p = fit(E, Dq, full, kind); vin = E.metric(apply(Dq, p, kind), full)
            xf = [E.metric(apply(Dq, fit(E, Dq, h, kind), kind), ~h) for h in (hA, ~hA)]
            flr = apply(Dr, p, kind)
            opR, opC = F.any_by_answer(flr, R['off']), F.any_by_answer(ruleC, R['off'])
            out[kind] = dict(A=p['A'], tau_lo=p['tau_lo'], pseudo_in=vin, pseudo_xfit=float(np.mean(xf)), xfit=xf,
                             real_zero=P.zero_share(flr, R['off']), real_keep=float(flr.sum() / R['f'].sum()),
                             newly_closed=int(np.sum(opC & ~opR)), newly_opened=int(np.sum(~opC & opR)),
                             pred_changed=int(np.sum(P.L.pb_predict(flr, R['off']) != P.L.pb_predict(ruleC, R['off']))),
                             real_open_by_m={int(mm): round(float(opR[R['m'] == mm].mean()), 3) for mm in range(1, 6)},
                             tau_hi_by_m={int(mm): round(float(sidak_tau(p['ref'], p['A'], np.array([mm]))[0]), 3) for mm in range(1, 6)},
                             curve_every5=[round(float(v), 2) for v in p['curve'][::5]])
            if bench == 'processbench':
                out[kind]['real_open_by_sub'] = {s: round(float(opR[R['sub'] == s].mean()), 3) for s in P.L.SUBSETS}
            print(bench, kind, json.dumps(P.RA.rnd(out[kind], 3)), flush=True)
        RES[bench] = out
    json.dump(P.RA.rnd(RES, 4), open(f'{P.OUT}/EXPLORE6.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
