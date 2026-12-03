"""agentP5 frozen evaluation on dev (LABEL-USING). Written after FROZEN.md; flags come from out/FLAGS_<bench>.npz written
by freeze_flags.py before any label of them was read (hashes checked below). Then marked post-evaluation diagnostics
(label-using; no rule changes)."""
import sys, json, hashlib, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1'); sys.path.insert(0, f'{WS}/agentS2'); sys.path.insert(0, f'{WS}/agentP5')
from common import load_dev, RA, L  # noqa: E402
import p5lib as P  # noqa: E402
import freeze_flags as FF  # noqa: E402

OUT = f'{WS}/agentP5/out'
NPZ_SHA = {'processbench': '849706b67662f43135f8ffb2c839fade2b7875c44f15ca4f559e47019fa08c93',
           'prmbench': 'eed158a44adb2bb3fb8e3a36cd4fa7ce1dc28e9d0d8384cdfa73a03f85b3484c'}
VARS = FF.VARIANTS


def zero_share(fl, off):
    return float(np.mean(np.add.reduceat(fl.astype(int), off[:-1]) == 0))


def ci95(v):
    return L.ci(v)


def bonf(d):
    return [float(np.quantile(d[1:], .00833)), float(np.quantile(d[1:], .99167))]


def main():
    t0 = time.time(); R = {}; frozen = json.load(open(f'{OUT}/FROZEN_PARAMS.json'))
    for bench in ('processbench', 'prmbench'):
        assert hashlib.sha256(open(f'{OUT}/FLAGS_{bench}.npz', 'rb').read()).hexdigest() == NPZ_SHA[bench]
        B = load_dev(bench, draws=2000)
        Cd, f0, bd, gid = B['Cd'], B['f0'], B['bd'], B['gid']
        key = 'F1' if bench == 'processbench' else 'PRMScore'
        Z = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz'); F = np.load(f'{OUT}/FLAGS_{bench}.npz')
        assert (Z['uids'] == Cd.uids).all() and (F['uids'] == Cd.uids).all()
        arms = {'ruleC': Z['flagsC'], 'no_gate': f0}
        for v in VARS:
            arms[v] = F[v]; assert FF.sha(F[v]) == frozen[bench][v]['flags_sha256']
        M = {k: RA.score_flags(Cd, fl, bd.W, gid) for k, fl in arms.items()}
        res = {}
        for k, fl in arms.items():
            m = M[k]; d = dict(zero_flag_share=zero_share(fl, Cd.off), flag_keep_share=float(fl.sum() / f0.sum()))
            d[key] = float(m[key]); d[key + '_ci95'] = ci95(m['_boot'][key])
            if bench == 'processbench':
                d.update(SLA=float(m['SLA']), SLA_ci95=ci95(m['_boot']['SLA']), err_acc=float(m['err_acc']), clean_acc=float(m['clean_acc']))
                pm = L.pb_metrics(L.pb_predict(fl, Cd.off), Cd.lab, Cd.sub)
                d['per_subset'] = {s: dict(F1=pm[s]['F1'], err_acc=pm[s]['TPR'], clean_acc=pm[s]['TNR']) for s in L.SUBSETS}
            else:
                d.update(flag_rate=float(m['flag_rate']), open_share=float(m['open_share']), TPR_err=float(m['TPR_err']), FPR_err=float(m['FPR_err']))
            if k in VARS:
                d['vs'] = {}
                for ref in ('ruleC', 'no_gate'):
                    keys = [key, 'SLA'] if bench == 'processbench' else [key]
                    d['vs'][ref] = {}
                    for kk in keys:
                        dd = M[k]['_boot'][kk] - M[ref]['_boot'][kk]
                        d['vs'][ref][kk] = dict(delta=float(dd[0]), ci95=ci95(dd), ci9833_bonferroni=bonf(dd))
            res[k] = d
        R[bench] = dict(metric=key, arms=res)
        print(bench, f'{time.time() - t0:.0f}s')
        for k, d in res.items():
            line = f"  {k:24s} {key} {d[key]:.4f} [{d[key + '_ci95'][0]:.2f}, {d[key + '_ci95'][1]:.2f}] zero {d['zero_flag_share']:.3f}"
            if bench == 'processbench': line += f" err {d['err_acc']:.2f} clean {d['clean_acc']:.2f} SLA {d['SLA']:.2f}"
            if 'vs' in d:
                v = d['vs']['ruleC'][key]; line += f" | vs C {v['delta']:+.3f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] bonf [{v['ci9833_bonferroni'][0]:+.2f}, {v['ci9833_bonferroni'][1]:+.2f}]"
            print(line, flush=True)
        # ---------------- post-evaluation diagnostics (LABEL-USING; rules unchanged)
        diag = {}
        prC = L.pb_predict(Z['flagsC'], Cd.off)
        if bench == 'processbench':
            y = Cd.lab >= 0
            diag['share_err_answers_first_error_at_step0'] = float(np.mean(Cd.lab[y] == 0))
            diag['share_err_answers_first_error_at_step0_by_subset'] = {s: float(np.mean(Cd.lab[y & (Cd.sub == s)] == 0)) for s in L.SUBSETS}
            diag['ruleC_hits_at_step0_share_of_hits'] = float(np.mean(prC[y & (prC == Cd.lab)] == 0))
            for v in VARS:
                pr = L.pb_predict(arms[v], Cd.off)
                hC = (prC == Cd.lab) & y; hV = (pr == Cd.lab) & y; cC = (prC == -1) & ~y; cV = (pr == -1) & ~y
                diag[v] = dict(err_hits_gained=int((hV & ~hC).sum()), err_hits_lost=int((hC & ~hV).sum()),
                               err_hits_lost_at_step0=int((hC & ~hV & (Cd.lab == 0)).sum()),
                               clean_gained=int((cV & ~cC).sum()), clean_lost=int((cC & ~cV).sum()),
                               n_err=int(y.sum()), n_clean=int((~y).sum()))
        else:
            y = Cd.y_ans
            fe = np.array([np.flatnonzero(Cd.err[a:b])[0] if Cd.err[a:b].any() else -1 for a, b in zip(Cd.off[:-1], Cd.off[1:])])
            diag['share_wrong_answers_first_error_at_step0'] = float(np.mean(fe[y] == 0))
            for v in ('ruleC',) + VARS:
                fl = arms[v]; pr = L.pb_predict(fl, Cd.off)
                hit = np.add.reduceat((fl & Cd.err).astype(int), Cd.off[:-1]) > 0
                diag[v] = dict(first_flag_is_first_error_wrong=float(np.mean(pr[y] == fe[y])), any_flag_hits_error_wrong=float(hit[y].mean()))
        # real-label beta curves (synthetic vs real optimum), tau from each head's own pseudo-clean reference
        c = P.build(bench); sc, _ = FF.variant_scores(c)
        curves = {}
        for nm in ('ref',) + VARS:
            a, b, d_ = sc[nm]
            if nm != 'ref': assert np.allclose(a, F[f'sg_{nm}'], atol=1e-12)
            fp = P.FastPseudo(c, np.r_[b, d_]); taus = P.taus_of(fp.refv)
            vals = np.array([RA.score_flags(Cd, f0 & (a > t))[key] for t in taus])
            ib = int(np.argmax(vals)); syn = frozen[bench][nm]['beta']
            curves[nm] = dict(real_argmax_beta=float(P.ALPHAS[ib]), real_max=float(vals[ib]), synthetic_beta=syn,
                              real_at_synthetic_beta=float(vals[int(round(syn * 100))]),
                              curve={f'{be:.2f}': round(float(x), 3) for be, x in zip(P.ALPHAS, vals) if round(be * 100) % 5 == 0})
        diag['real_beta_curves'] = curves
        R[bench]['diagnostics_LABEL_USING_post_eval'] = diag
        print('  diag', json.dumps(RA.rnd({k: v for k, v in diag.items() if k != 'real_beta_curves'}, 4)))
        print('  curves', {k: (v['synthetic_beta'], v['real_argmax_beta'], round(v['real_max'], 3), round(v['real_at_synthetic_beta'], 3)) for k, v in curves.items()}, flush=True)
    # promising (brief): both benchmarks
    prom = {}
    for v in VARS:
        pb = R['processbench']['arms'][v]['vs']['ruleC']['F1']; pr = R['prmbench']['arms'][v]['vs']['ruleC']['PRMScore']
        prom[v] = dict(pb_lower95_gt0=bool(pb['ci95'][0] > 0), prmb_delta_ge_m020=bool(pr['delta'] >= -.20), prmb_upper95_gt0=bool(pr['ci95'][1] > 0))
        prom[v]['promising'] = bool(all(prom[v].values()))
    R['promising'] = prom; R['seconds'] = time.time() - t0
    print(json.dumps(prom, indent=1))
    json.dump(RA.rnd(R, 5), open(f'{OUT}/EVAL.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
