"""agentP3 frozen evaluation (LABEL-USING). Variants come from out/RULES_P3_<bench>.npz written by rules.py before any label
of them was read (FROZEN.md). Then the pre-declared, clearly marked post-evaluation diagnostics. Rules are not changed."""
import sys, json, time, pickle, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
import rules as RU
L, RA = P3.L, P3.RA
ARMS = ('no_gate', 'RuleC', 'V1', 'V2', 'V3')


def bonf(m, ref, key):
    d = m['_boot'][key][1:] - ref['_boot'][key][1:]
    return [float(np.quantile(d, .00833)), float(np.quantile(d, .99167))]


def main():
    t0 = time.time(); R = {}
    LF = json.load(open(f'{P3.OUT}/RULES_P3_LABELFREE.json'))
    for bench in ('processbench', 'prmbench'):
        B = P3.load_dev(bench, draws=2000); Cd, f0, bd, gid = B['Cd'], B['f0'], B['bd'], B['gid']; off = Cd.off
        key = 'F1' if bench == 'processbench' else 'PRMScore'
        Z = np.load(f'{P3.OUT}/RULES_P3_{bench}.npz'); assert (Z['uids'] == Cd.uids).all()
        S2 = np.load(f'{P3.WS}/agentS2/out/RULES_{bench}.npz'); assert np.array_equal(S2['flagsC'], Z['flagsC'])
        fl = dict(no_gate=f0, RuleC=Z['flagsC'], V1=Z['V1'], V2=Z['V2'], V3=Z['V3'])
        M = {a: RA.score_flags(Cd, fl[a], bd.W, gid) for a in ARMS}
        res = {}
        for a in ARMS:
            m = M[a]; d = dict(zero_flag_share=P3.zero_share(fl[a], off), n_flags=int(fl[a].sum()))
            d[key] = float(m[key]); d[key + '_ci95'] = L.ci(m['_boot'][key])
            if bench == 'processbench':
                pm = L.pb_metrics(L.pb_predict(fl[a], off), Cd.lab, Cd.sub)
                d.update(SLA=m['SLA'], err_acc=m['err_acc'], clean_acc=m['clean_acc'], per_subset_F1={s: pm[s]['F1'] for s in L.SUBSETS},
                         per_subset_err_acc={s: pm[s]['TPR'] for s in L.SUBSETS}, per_subset_clean_acc={s: pm[s]['TNR'] for s in L.SUBSETS})
            else:
                d.update(flag_rate=m['flag_rate'], TPR_err=m['TPR_err'], FPR_err=m['FPR_err'])
            if a in ('V1', 'V2', 'V3'):
                dc = RA.diff_ci(m, M['RuleC'], key)
                d['vs_RuleC'] = dict(delta=dc['delta'], ci95=dc['ci'], ci9833_bonferroni=bonf(m, M['RuleC'], key))
                dn = RA.diff_ci(m, M['no_gate'], key); d['vs_no_gate'] = dict(delta=dn['delta'], ci95=dn['ci'])
                if bench == 'processbench':
                    d['vs_RuleC']['SLA'] = RA.diff_ci(m, M['RuleC'], 'SLA')
            res[a] = d
        R[bench] = dict(metric=key, arms=res)
        # ---------------- post-evaluation diagnostics (LABEL-USING; rules unchanged)
        diag = {}
        pC = L.pb_predict(fl['RuleC'], off)
        if bench == 'processbench':
            lab = Cd.lab; wrong = lab >= 0
            for a in ('V1', 'V2', 'V3'):
                pV = L.pb_predict(fl[a], off); hC = pC == lab; hV = pV == lab
                closed = (pC >= 0) & (pV < 0); opened = (pC < 0) & (pV >= 0); moved = (pC >= 0) & (pV >= 0) & (pC != pV)
                diag[a] = dict(
                    closed=dict(n=int(closed.sum()), clean=int((closed & ~wrong).sum()), wrong_C_hit=int((closed & wrong & hC).sum()),
                                wrong_C_miss=int((closed & wrong & ~hC).sum())),
                    opened=dict(n=int(opened.sum()), clean=int((opened & ~wrong).sum()), wrong_V_hit=int((opened & wrong & hV).sum()),
                                wrong_V_miss=int((opened & wrong & ~hV).sum())),
                    relocated=dict(n=int(moved.sum()), clean=int((moved & ~wrong).sum()), C_hit_to_V_miss=int((moved & wrong & hC & ~hV).sum()),
                                   C_miss_to_V_hit=int((moved & wrong & ~hC & hV).sum()), both_miss=int((moved & wrong & ~hC & ~hV).sum())))
        else:
            k = Cd.keep; err = Cd.err
            for a in ('V1', 'V2', 'V3'):
                add = fl[a] & ~fl['RuleC'] & k; rem = fl['RuleC'] & ~fl[a] & k
                diag[a] = dict(added_flags=int(add.sum()), added_error_share=float(err[add].mean()) if add.any() else None,
                               removed_flags=int(rem.sum()), removed_error_share=float(err[rem].mean()) if rem.any() else None,
                               RuleC_flag_error_share=float(err[fl['RuleC'] & k].mean()), step_error_rate=float(err[k].mean()))
        # real dev curves of the threshold parameters (synthetic vs real optimum)
        Zc = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Zc['real'], Zc['ps']
        offp, sgp, fp = ps['off'], ps['sg'], ps['f']; cl_row = np.arange(offp[-1]) < offp[ps['npair']]
        sgr = real['sg']; Ir = RU.inter_cand(f0, sgr, off); Ip = RU.inter_cand(fp, sgp, offp)
        refI = sgp[cl_row & Ip]; refC = sgp[cl_row & fp]; mp = RU.mean_over_flags(sgp, fp, offp); refm = mp[ps['kerr'] < 0]
        mr = RU.mean_over_flags(sgr, f0, off); tI = LF[bench]['V1']['tauI']
        base3 = (Ir & (sgr > tI)) | RU.first_flag_mask(f0, off)
        curves = {}
        for nm, mk, ref in (('RuleC_beta', lambda t: f0 & (sgr > t), refC), ('V1_beta', lambda t: Ir & (sgr > t), refI),
                            ('V3_b', lambda t: base3 & L.expand(mr > t, off), refm)):
            cv = np.array([RA.score_flags(Cd, mk(P3.qtau(ref, b)))[key] for b in P3.GRID]); ib = int(np.argmax(cv))
            curves[nm] = dict(real_argmax=float(P3.GRID[ib]), real_max=float(cv[ib]),
                              curve={f'{b:.2f}': round(float(c), 3) for b, c in zip(P3.GRID, cv) if round(b * 100) % 5 == 0})
        syn = dict(RuleC_beta=LF[bench]['RuleC']['beta'], V1_beta=LF[bench]['V1']['beta'], V3_b=LF[bench]['V3']['b'])
        for nm in curves: curves[nm]['synthetic_choice'] = syn[nm]
        diag['parameter_curves'] = curves
        R[bench]['diagnostics_LABEL_USING_post_eval'] = diag
        print(bench, json.dumps(RA.rnd({a: {k: v for k, v in d.items() if k not in ('per_subset_err_acc', 'per_subset_clean_acc')} for a, d in res.items()}, 3)))
        print(' diag', json.dumps(RA.rnd({k: v for k, v in diag.items() if k != 'parameter_curves'}, 3)))
        print(' curves', json.dumps(RA.rnd({k: {a: b for a, b in v.items() if a != 'curve'} for k, v in curves.items()}, 3)), flush=True)
    for a in ('V1', 'V2', 'V3'):
        pb = R['processbench']['arms'][a]['vs_RuleC']; pr = R['prmbench']['arms'][a]['vs_RuleC']
        R.setdefault('promising', {})[a] = bool(pb['ci95'][0] > 0 and pr['delta'] >= -.20 and pr['ci95'][1] > 0)
    R['seconds'] = round(time.time() - t0, 1)
    json.dump(RA.rnd(R, 4), open(f'{P3.OUT}/EVAL.json', 'w'), indent=1)
    print('promising', R['promising'], 'seconds', R['seconds'])


if __name__ == '__main__':
    main()
