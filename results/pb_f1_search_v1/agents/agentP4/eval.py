"""LABEL-USING, written after FROZEN.md (2026-11-22 11:19 IST). Pre-declared evaluation of the frozen agentP4 variants
(out/RULES_<bench>.npz) vs Rule C and no gate, then post-evaluation diagnostics (marked; the rules are not changed):
real dev curve over tau, real optimum, synthetic-vs-real gap of every explored configuration, contamination tables."""
import sys, json, time, hashlib, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1'); sys.path.insert(0, f'{WS}/agentP4')
from common import load_dev, RA, L
import design as DG
OUT = f'{WS}/agentP4/out'
VARS = ('V1', 'V2', 'V3')
FROZEN_FLAG_SHA = {'processbench': {'V1': '1215763a5ea942d0', 'V2': 'f785a1a4302e586d', 'V3': '784aed7c15cb0858'},
                   'prmbench': {'V1': '132b6de5412c6f14', 'V2': 'a3b1e18bd90dd89f', 'V3': 'b99568fe0b531d6b'}}


def sha(fl):
    return hashlib.sha256(np.packbits(fl).tobytes()).hexdigest()[:16]


def zero_share(fl, off):
    return float(np.mean(np.add.reduceat(fl.astype(int), off[:-1]) == 0))


def pb_subset_boot(C, pred, Wd, gi):
    """Per-subset F1 over bootstrap draws (mirrors RA.pb_boot)."""
    G = Wd.shape[1]; hit = (pred == C.lab).astype(float); err = C.lab != -1; out = {}
    for s in L.SUBSETS:
        e = (C.sub == s) & err; k = (C.sub == s) & ~err
        he = np.bincount(gi[e], hit[e], G); ne = np.bincount(gi[e], None, G)
        hk = np.bincount(gi[k], (pred[k] == -1).astype(float), G); nk = np.bincount(gi[k], None, G)
        ea = 100 * (Wd @ he) / np.maximum(Wd @ ne, 1); ca = 100 * (Wd @ hk) / np.maximum(Wd @ nk, 1)
        out[s] = np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-12), 0)
    return out


def bonf(d):
    return [float(np.quantile(d[1:], .05 / 6)), float(np.quantile(d[1:], 1 - .05 / 6))]


def real_curve(Cd, f0, sg, key, taus):
    return np.array([RA.score_flags(Cd, f0 & (sg > t))[key] for t in taus])


def main():
    t0 = time.time(); R = dict(frozen='FROZEN.md 2026-11-22 11:19 IST', benchmarks={})
    for bench in ('processbench', 'prmbench'):
        B = load_dev(bench, draws=2000); Cd, f0, sgC, bd, gid = B['Cd'], B['f0'], B['sgC'], B['bd'], B['gid']
        key = 'F1' if bench == 'processbench' else 'PRMScore'
        Z = np.load(f'{OUT}/RULES_{bench}.npz'); assert (Z['uids'] == Cd.uids).all()
        S2 = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz'); assert (S2['uids'] == Cd.uids).all()
        for v in VARS: assert sha(Z[f'flags{v}']) == FROZEN_FLAG_SHA[bench][v], (bench, v)
        arms = {'ruleC': S2['flagsC'], 'no_gate': f0, **{v: Z[f'flags{v}'] for v in VARS}}
        M = {a: RA.score_flags(Cd, fl, bd.W, gid) for a, fl in arms.items()}
        res = {}
        for a, fl in arms.items():
            m = M[a]; d = dict(zero_flag_share=zero_share(fl, Cd.off), kept_gap_flag_share=float(fl.sum() / f0.sum()))
            d[key] = float(m[key]); d[key + '_ci'] = L.ci(m['_boot'][key])
            if bench == 'processbench':
                d.update(err_acc=m['err_acc'], clean_acc=m['clean_acc'], SLA=m['SLA'], SLA_ci=L.ci(m['_boot']['SLA']))
                pred = L.pb_predict(fl, Cd.off); sb = pb_subset_boot(Cd, pred, bd.W, gid); pm = L.pb_metrics(pred, Cd.lab, Cd.sub)
                d['per_subset'] = {s: dict(F1=float(sb[s][0]), F1_ci=L.ci(sb[s]), err_acc=pm[s]['TPR'], clean_acc=pm[s]['TNR']) for s in L.SUBSETS}
                d['_sub_boot'] = sb
            else:
                d.update(flag_rate=m['flag_rate'], TPR_err=m['TPR_err'], FPR_err=m['FPR_err'])
            if a in VARS:
                d['vs'] = {}
                for ref in ('ruleC', 'no_gate'):
                    dd = M[a]['_boot'][key] - M[ref]['_boot'][key]
                    d['vs'][ref] = dict(delta=float(dd[0]), ci95=L.ci(dd), ci_bonf9833=bonf(dd))
                    if bench == 'processbench':
                        for kk in ('SLA',):
                            dd2 = M[a]['_boot'][kk] - M[ref]['_boot'][kk]; d['vs'][ref][kk] = dict(delta=float(dd2[0]), ci95=L.ci(dd2))
            res[a] = d
        if bench == 'processbench':
            for a in VARS:
                res[a]['vs']['ruleC']['per_subset_F1'] = {s: dict(delta=float(res[a]['_sub_boot'][s][0] - res['ruleC']['_sub_boot'][s][0]),
                                                                  ci95=L.ci(res[a]['_sub_boot'][s] - res['ruleC']['_sub_boot'][s])) for s in L.SUBSETS}
                res[a]['vs']['ruleC']['err_acc_delta'] = res[a]['err_acc'] - res['ruleC']['err_acc']
                res[a]['vs']['ruleC']['clean_acc_delta'] = res[a]['clean_acc'] - res['ruleC']['clean_acc']
            for a in res: res[a].pop('_sub_boot', None)
        R['benchmarks'][bench] = dict(metric=key, arms=res)
        print(bench, f'{time.time() - t0:.0f}s', flush=True)
        for a, d in res.items():
            print(' ', a, json.dumps({x: (round(y, 3) if isinstance(y, float) else y) for x, y in d.items() if x not in ('vs', 'per_subset')}))
            if 'vs' in d: print('    vs', json.dumps(RA.rnd(d['vs'], 3)))
        # ---------------------------------------------------------------- post-evaluation diagnostics (LABEL-USING)
        diag = {}
        vals = np.unique(sgC[f0]); taus = np.r_[-np.inf, vals]
        cv = real_curve(Cd, f0, sgC, key, taus); ib = int(np.argmax(cv))
        near = taus[cv >= cv[ib] - .25]
        diag['real_optimum_fine'] = dict(tau=float(taus[ib]), value=float(cv[ib]), zero_flag_share=zero_share(f0 & (sgC > taus[ib]), Cd.off),
                                         tau_range_within_0p25=[float(near.min()), float(near.max())], n_grid=int(len(taus)))
        Zc = DG.load(bench); ref = DG.ref_values(Zc, 'k', np.ones(len(Zc['k']), bool))
        bt = np.array([DG.tau_of(ref, b) for b in DG.BETAS]); bc = real_curve(Cd, f0, sgC, key, bt); jb = int(np.argmax(bc))
        diag['real_optimum_on_ruleC_beta_grid'] = dict(beta=float(DG.BETAS[jb]), tau=float(bt[jb]), value=float(bc[jb]),
                                                      curve={f'{b:.2f}': [round(float(t), 4), round(float(c), 3)] for b, t, c in zip(DG.BETAS, bt, bc) if 30 <= round(b * 100) <= 70})
        # synthetic-vs-real gap of every explored configuration (point tau and bootstrap-median tau)
        gaps = []
        def add(src, name, tau, kind):
            v = float(RA.score_flags(Cd, f0 & (sgC > tau))[key])
            gaps.append(dict(source=src, design=name, kind=kind, tau=round(float(tau), 4), real_value=round(v, 3),
                             regret_vs_real_opt=round(float(cv[ib] - v), 3), tau_minus_real_opt_tau=round(float(tau - taus[ib]), 4)))
        for src in ('EXPLORE1', 'EXPLORE2', 'EXPLORE3'):
            J = json.load(open(f'{OUT}/{src}_LABELFREE.json'))[bench]
            rows = J if isinstance(J, list) else J['rows']
            for r in rows:
                add(src, r['design'], r['tau'], 'point')
                if 'tau_boot_q' in r: add(src, r['design'], r['tau_boot_q'][1], 'bootstrap_median_200')
        CJ = json.load(open(f'{OUT}/CANDIDATES_LABELFREE.json'))[bench]
        for v in VARS: add('FROZEN', v, CJ[v]['tau'], 'bagged_500 (frozen)'); add('FROZEN', v, CJ[v]['point_tau_unbagged'], 'point (unbagged)')
        diag['synthetic_vs_real_gap'] = gaps
        # contamination of the pseudo-clean prefixes (parent's real first error <= k) by prefix-length half and keepB
        pj, k = Zc['pj'], Zc['k']; plen = k + 1; keepB = Zc['parent_first_flag'] > k; med = np.median(plen)
        if bench == 'processbench':
            fe = Cd.lab
        else:
            fe = np.array([np.flatnonzero(Cd.err[a:b])[0] if Cd.err[a:b].any() else -1 for a, b in zip(Cd.off[:-1], Cd.off[1:])])
        cont = (fe[pj] >= 0) & (fe[pj] <= k)
        w_len = None
        from explore2 import len_weights
        w_len = len_weights(Zc, plen, np.ones(len(k), bool))[0]
        diag['contamination'] = dict(all=float(cont.mean()), short=float(cont[plen <= med].mean()), long=float(cont[plen > med].mean()),
                                     keepB=float(cont[keepB].mean()), notB=float(cont[~keepB].mean()),
                                     length_weighted=float((w_len * cont).sum() / w_len.sum()),
                                     V3=float(cont[Zc['fam'] == 'V3'].mean()), V4=float(cont[Zc['fam'] == 'V4'].mean()),
                                     parent_wrong_share_full_answers=float((fe[pj] >= 0).mean()))
        R['benchmarks'][bench]['diagnostics_LABEL_USING_post_eval'] = diag
        print('  real optimum fine', json.dumps(RA.rnd(diag['real_optimum_fine'], 4)))
        print('  real optimum beta grid', json.dumps(RA.rnd({a: b for a, b in diag['real_optimum_on_ruleC_beta_grid'].items() if a != 'curve'}, 4)))
        print('  contamination', json.dumps(RA.rnd(diag['contamination'], 3)))
        for g in gaps:
            if g['source'] == 'FROZEN' or g['design'].startswith('RuleC'): print('   ', json.dumps(g))
        print(f'  {time.time() - t0:.0f}s', flush=True)
    # promising (brief rule 6)
    pb, pr = R['benchmarks']['processbench']['arms'], R['benchmarks']['prmbench']['arms']
    R['promising'] = {v: bool(pb[v]['vs']['ruleC']['ci95'][0] > 0 and pr[v]['vs']['ruleC']['delta'] >= -.20 and pr[v]['vs']['ruleC']['ci95'][1] > 0) for v in VARS}
    R['seconds'] = time.time() - t0
    print('promising', R['promising'])
    json.dump(RA.rnd(R, 4), open(f'{OUT}/EVAL.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
