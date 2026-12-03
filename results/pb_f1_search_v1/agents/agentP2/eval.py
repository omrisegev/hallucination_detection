"""agentP2 frozen evaluation (LABEL-USING). Written after FROZEN.md (2026-11-22 11:39 IST). Scores the three frozen
variants of out/RULES_P2_<bench>.npz on the dev labels, with paired question-group bootstrap differences vs Rule C and
vs no gate, then post-evaluation diagnostics that are marked as label-using and do not change any rule."""
import sys, json, time, pickle, hashlib, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L  # noqa: E402

OUT = f'{WS}/agentP2/out'
VARS = ('V1_SEL', 'V2_SDK', 'V3_SDG')
SHA = {'processbench': {'V1_SEL': '9f3145fb7591fa64', 'V2_SDK': 'ab75949b00f61175', 'V3_SDG': '1fa341601580cb7b'},
       'prmbench': {'V1_SEL': '0edc4aa19bd4fca7', 'V2_SDK': 'cc500d257796fcfe', 'V3_SDG': '2f987c02063dbea1'}}
TAUS = np.round(np.arange(-.5, 4.5001, .05), 2)
GRID = np.round(np.arange(0, 1.0001, .01), 2)
BONF = (.05 / 3 / 2, 1 - .05 / 3 / 2)


def sha(x):
    return hashlib.sha256(np.packbits(np.asarray(x, bool)).tobytes()).hexdigest()[:16]


def ci95(v):
    return [float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5))]


def cib(v):
    return [float(np.quantile(v[1:], BONF[0])), float(np.quantile(v[1:], BONF[1]))]


def zero_share(fl, off):
    return float(np.mean(np.add.reduceat(fl.astype(int), off[:-1]) == 0))


def pb_parts(C, pred, Wd, gi):
    """Per draw: average F1 (== RA.pb_boot F1), macro err-acc (== SLA), macro clean-acc, per-subset F1."""
    G = Wd.shape[1]; hit = (pred == C.lab).astype(float); err = C.lab != -1
    out = {'F1': 0., 'err_acc': 0., 'clean_acc': 0.}
    for s in L.SUBSETS:
        e = (C.sub == s) & err; k = (C.sub == s) & ~err
        he = np.bincount(gi[e], hit[e], G); ne = np.bincount(gi[e], None, G)
        hk = np.bincount(gi[k], (pred[k] == -1).astype(float), G); nk = np.bincount(gi[k], None, G)
        ea = 100 * (Wd @ he) / np.maximum(Wd @ ne, 1); ca = 100 * (Wd @ hk) / np.maximum(Wd @ nk, 1)
        f1 = np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-12), 0)
        out[f'F1_{s}'] = f1; out['F1'] = out['F1'] + f1 / 4; out['err_acc'] = out['err_acc'] + ea / 4
        out['clean_acc'] = out['clean_acc'] + ca / 4
    return out


def score(bench, Cd, fl, Wd, gi):
    m = RA.score_flags(Cd, fl, Wd, gi)
    if bench == 'processbench':
        pred = L.pb_predict(fl, Cd.off); parts = pb_parts(Cd, pred, Wd, gi)
        assert abs(parts['F1'][0] - m['F1']) < 1e-9 and np.allclose(parts['F1'], m['_boot']['F1'])
        assert abs(parts['err_acc'][0] - m['err_acc']) < 1e-9 and abs(parts['clean_acc'][0] - m['clean_acc']) < 1e-9
        m['_boot'].update(parts)
    return m


def main():
    t0 = time.time(); RES = {}
    for bench in ('processbench', 'prmbench'):
        B = load_dev(bench, draws=2000); Cd, f0, bd, gid = B['Cd'], B['f0'], B['bd'], B['gid']
        key = 'F1' if bench == 'processbench' else 'PRMScore'
        Z = np.load(f'{OUT}/RULES_P2_{bench}.npz'); assert (Z['uids'] == Cd.uids).all()
        S2 = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz'); assert np.array_equal(S2['flagsC'], Z['ruleC'])
        for v in VARS: assert sha(Z[v]) == SHA[bench][v], (bench, v)
        arms = {'no_gate': f0, 'ruleC': S2['flagsC'], **{v: Z[v] for v in VARS}}
        M = {k: score(bench, Cd, fl, bd.W, gid) for k, fl in arms.items()}
        res = {}
        for k, fl in arms.items():
            m = M[k]; d = dict(zero_flag_share=zero_share(fl, Cd.off), keep_share_of_gap=float(fl.sum() / f0.sum()))
            d[key] = float(m[key]); d[key + '_ci95'] = ci95(m['_boot'][key])
            if bench == 'processbench':
                d.update(SLA=float(m['SLA']), err_acc=float(m['err_acc']), clean_acc=float(m['clean_acc']),
                         F1_by_subset={s: float(m['_boot'][f'F1_{s}'][0]) for s in L.SUBSETS})
            if k in VARS:
                dd = m['_boot'][key] - M['ruleC']['_boot'][key]
                d['vs_ruleC'] = {key: dict(delta=float(dd[0]), ci95=ci95(dd), ci_bonf9833=cib(dd))}
                dn = m['_boot'][key] - M['no_gate']['_boot'][key]
                d['vs_no_gate'] = {key: dict(delta=float(dn[0]), ci95=ci95(dn))}
                if bench == 'processbench':
                    for kk in ('err_acc', 'clean_acc', 'SLA') + tuple(f'F1_{s}' for s in L.SUBSETS):
                        src = 'SLA' if kk == 'SLA' else kk
                        x = m['_boot'][src] - M['ruleC']['_boot'][src]
                        d['vs_ruleC'][kk] = dict(delta=float(x[0]), ci95=ci95(x))
            res[k] = d
        RES[bench] = dict(metric=key, arms=res)
        print(bench, json.dumps(RA.rnd({k: {a: b for a, b in v.items() if not a.startswith('vs')} for k, v in res.items()}, 3)), flush=True)
        for v in VARS:
            print('  ', v, json.dumps(RA.rnd({'vs_ruleC': res[v]['vs_ruleC'], 'vs_no_gate': res[v]['vs_no_gate']}, 3)), flush=True)
        # ---------------------------------------------------------- POST-EVALUATION DIAGNOSTICS (LABEL-USING; rules unchanged)
        diag = {}
        X = pickle.load(open(f'{OUT}/DATA_{bench}.pkl', 'rb')); Q, R = X['Q'], X['R']
        assert (R['uids'] == Cd.uids).all()
        RJ = json.load(open(f'{OUT}/RULES_P2.json'))[bench]
        tau_c = RJ['rule_c']['tau']
        # (a) V1: real per-stratum optimum (others at Rule C tau) vs synthetic choice
        if bench == 'processbench': lab = R['sub']
        else: lab = np.searchsorted(np.array(RJ['V1_SEL']['length_edges']), R['n'])
        lstep = np.repeat(lab, np.diff(Cd.off)); a = {}
        for s, info in RJ['V1_SEL']['strata'].items():
            ss = s if bench == 'processbench' else int(s); ins = lstep == ss
            cv = np.array([RA.score_flags(Cd, f0 & (R['sg'] > np.where(ins, t, tau_c)))[key] for t in TAUS])
            a[s] = dict(synthetic_tau=info['tau_point'], adopted=info['adopt'], real_argmax_tau=float(TAUS[int(np.argmax(cv))]),
                        real_max=float(cv.max()), real_at_ruleC_tau=float(RA.score_flags(Cd, f0 & (R['sg'] > tau_c))[key]),
                        real_at_synthetic_tau=float(cv[int(np.argmin(np.abs(TAUS - info['tau_point'])))]))
        diag['V1_real_stratum_optimum'] = a
        # (b) V2 / V3: real curve over A vs synthetic A (same reference as rules.py)
        e = Q['off'][Q['npair']]; ref = np.sort(Q['sg'][:e][Q['f'][:e]])
        def sidak_tau(A, m):
            p = 1 - (1 - A) ** (1. / np.maximum(m, 1))
            return np.where(p >= 1, -np.inf, np.where(p <= 0, ref.max(), np.quantile(ref, np.clip(1 - p, 0, 1))))
        th = lambda A: np.repeat(sidak_tau(A, R['m']), np.diff(Cd.off))
        cv2 = np.array([RA.score_flags(Cd, f0 & (R['sg'] > th(A)))[key] for A in GRID])
        def v3(A):
            op = np.add.reduceat((f0 & (R['sg'] > th(A))).astype(int), Cd.off[:-1]) > 0
            return f0 & (R['sg'] > tau_c) & np.repeat(op, np.diff(Cd.off))
        cv3 = np.array([RA.score_flags(Cd, v3(A))[key] for A in GRID])
        cvC = []
        for b in GRID:
            t = -np.inf if b >= 1 else (ref.max() if b <= 0 else np.quantile(ref, 1 - b)); cvC.append(RA.score_flags(Cd, f0 & (R['sg'] > t))[key])
        cvC = np.array(cvC)
        diag['real_curves'] = dict(
            ruleC=dict(synthetic_beta=RJ['rule_c']['beta'], real_argmax_beta=float(GRID[int(np.argmax(cvC))]), real_max=float(cvC.max())),
            V2_SDK=dict(synthetic_A=RJ['V2_SDK']['A'], real_argmax_A=float(GRID[int(np.argmax(cv2))]), real_max=float(cv2.max()),
                        every5={f'{A:.2f}': round(float(v), 3) for A, v in zip(GRID[::5], cv2[::5])}),
            V3_SDG=dict(synthetic_A=RJ['V3_SDG']['A'], real_argmax_A=float(GRID[int(np.argmax(cv3))]), real_max=float(cv3.max()),
                        every5={f'{A:.2f}': round(float(v), 3) for A, v in zip(GRID[::5], cv3[::5])}))
        # (c) composition of the answers each variant newly closes / opens (vs Rule C)
        opC = np.add.reduceat(S2['flagsC'].astype(int), Cd.off[:-1]) > 0
        predC = L.pb_predict(S2['flagsC'], Cd.off)
        comp = {}
        for v in VARS:
            op = np.add.reduceat(Z[v].astype(int), Cd.off[:-1]) > 0; pred = L.pb_predict(Z[v], Cd.off)
            nc = opC & ~op; no = ~opC & op; moved = opC & op & (pred != predC)
            c = dict(newly_closed=int(nc.sum()), newly_opened=int(no.sum()), location_changed=int(moved.sum()))
            if bench == 'processbench':
                y = Cd.y_ans; hitC = (predC == Cd.lab) & y; hit = (pred == Cd.lab) & y
                c.update(newly_closed_wrong_share=float(y[nc].mean()) if nc.any() else None,
                         newly_closed_ruleC_hits=int(hitC[nc].sum()), newly_opened_wrong_share=float(y[no].mean()) if no.any() else None,
                         newly_opened_hits=int(hit[no].sum()), location_changed_wrong=int(y[moved].sum()),
                         location_hits_gained=int((hit & ~hitC)[moved].sum()), location_hits_lost=int((hitC & ~hit)[moved].sum()))
            else:
                y = Cd.y_ans; sc = Cd.cls != 'correct'
                c.update(newly_closed_scored_share=float(sc[nc].mean()) if nc.any() else None,
                         newly_opened_scored_share=float(sc[no].mean()) if no.any() else None,
                         TPR_err=float(RA.score_flags(Cd, Z[v])['TPR_err']), FPR_err=float(RA.score_flags(Cd, Z[v])['FPR_err']))
            comp[v] = c
        if bench == 'prmbench':
            mc = RA.score_flags(Cd, S2['flagsC']); comp['ruleC'] = dict(TPR_err=float(mc['TPR_err']), FPR_err=float(mc['FPR_err']))
        diag['change_composition'] = comp
        # (d) PB decomposition of V2 into answer gate (V3 - Rule C) and location (V2 - V3)
        if bench == 'processbench':
            dec = {}
            for nm, a_, b_ in (('gate_V3_minus_ruleC', 'V3_SDG', 'ruleC'), ('location_V2_minus_V3', 'V2_SDK', 'V3_SDG')):
                dec[nm] = {kk: dict(delta=float((M[a_]['_boot'][kk] - M[b_]['_boot'][kk])[0]), ci95=ci95(M[a_]['_boot'][kk] - M[b_]['_boot'][kk]))
                           for kk in ('F1', 'err_acc', 'clean_acc')}
            diag['PB_decomposition'] = dec
        RES[bench]['diagnostics_LABEL_USING_post_eval'] = diag
        print('  diag', json.dumps(RA.rnd(diag, 3)), flush=True)
    RES['seconds'] = time.time() - t0
    json.dump(RA.rnd(RES, 4), open(f'{OUT}/EVAL.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
