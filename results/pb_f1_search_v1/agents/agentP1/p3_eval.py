"""LABEL-USING frozen evaluation of agentP1's three variants (FROZEN.md, written before this file), dev only.
Then the pre-declared post-evaluation diagnostics D1-D4 (rules unchanged)."""
import sys, json, time, hashlib, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L  # noqa: E402

OUT = f'{WS}/agentP1/out'
VARS = ('V1_CPG', 'V2_CPP', 'V3_MIN')
HASH = {'p1_lib.py': 'bf757d8a149163056cc373594503d5af4f87f0243703bdde9daa51bc8cdbf4c3',
        'p2_rules.py': '26935a2620181ba187aa5a173689644c8ecbd72db5112fa940078ef6e0d3c1b6',
        'out/RULES_P1_processbench.npz': 'a853e7b8af970db409ab28f978d48ee04fe9e020ba11b98770e7f8788d7a0a09',
        'out/RULES_P1_prmbench.npz': '06f596bb6c6dffe9fa800b7a611a6838ee4c28f5603355603080cd3903180b3e',
        'out/RULES_P1_LABELFREE.json': '933cc99485975c4e1c3849140a329b11d1f8505b02577786dd6f99ae2a5ec421'}
SUBS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')


def zero_share(fl, off):
    return float(np.mean(np.add.reduceat(fl.astype(int), off[:-1]) == 0))


def bonf(a, b, key):
    d = a['_boot'][key][1:] - b['_boot'][key][1:]
    return [float(np.quantile(d, .00833)), float(np.quantile(d, .99167))]


def first_err(err, off):
    return np.array([np.flatnonzero(err[a:b])[0] if err[a:b].any() else -1 for a, b in zip(off[:-1], off[1:])])


def main():
    t0 = time.time()
    for fn, h in HASH.items():
        assert hashlib.sha256(open(f'{WS}/agentP1/{fn}', 'rb').read()).hexdigest() == h, f'frozen file changed: {fn}'
    LF = json.load(open(f'{OUT}/RULES_P1_LABELFREE.json'))
    R = {'frozen_hashes_verified': True}
    for bench in ('processbench', 'prmbench'):
        B = load_dev(bench, draws=2000); Cd, f0, bd, gid = B['Cd'], B['f0'], B['bd'], B['gid']
        Z = np.load(f'{OUT}/RULES_P1_{bench}.npz'); assert (Z['uids'] == Cd.uids).all()
        S2 = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz'); assert np.array_equal(S2['flagsC'], Z['flagsC'])
        key = 'F1' if bench == 'processbench' else 'PRMScore'
        arms = {'no_gate': f0, 'rule_C': Z['flagsC'], **{v: Z[f'flags_{v}'] for v in VARS}}
        M = {a: RA.score_flags(Cd, fl, bd.W, gid) for a, fl in arms.items()}
        res = {}
        for a, fl in arms.items():
            m = M[a]; d = dict(zero_flag_share=zero_share(fl, Cd.off), n_flags=int(fl.sum()))
            d[key] = float(m[key]); d[key + '_ci'] = L.ci(m['_boot'][key])
            if bench == 'processbench':
                pred = L.pb_predict(fl, Cd.off); pm = L.pb_metrics(pred, Cd.lab, Cd.sub)
                d.update(err_acc=m['err_acc'], err_acc_ci=L.ci(m['_boot']['SLA']), clean_acc=m['clean_acc'],
                         per_subset={s: dict(F1=pm[s]['F1'], err_acc=pm[s]['TPR'], clean_acc=pm[s]['TNR']) for s in SUBS})
            else:
                d.update(flag_rate=m['flag_rate'], TPR_err=m['TPR_err'], FPR_err=m['FPR_err'])
            if a in VARS:
                vs = {}
                for ref in ('rule_C', 'no_gate'):
                    vs[ref] = {key: dict(RA.diff_ci(m, M[ref], key), bonferroni_9833=bonf(m, M[ref], key))}
                    if bench == 'processbench':
                        vs[ref]['err_acc'] = dict(RA.diff_ci(m, M[ref], 'SLA'), bonferroni_9833=bonf(m, M[ref], 'SLA'))
                        vs[ref]['clean_acc'] = dict(delta=float(m['clean_acc'] - M[ref]['clean_acc']))
                        vs[ref]['per_subset_F1'] = {s: d['per_subset'][s]['F1'] - res[ref]['per_subset'][s]['F1'] for s in SUBS}
                d['vs'] = vs
            res[a] = d
        if bench == 'processbench':
            predC = L.pb_predict(Z['flagsC'], Cd.off); clean = ~Cd.y_ans
            for v in VARS:
                pv = L.pb_predict(Z[f'flags_{v}'], Cd.off)
                assert np.array_equal(pv[clean] == -1, predC[clean] == -1)       # clean-acc identical by construction
        R[bench] = dict(metric=key, arms=res)
        # ---------------- pre-declared post-evaluation diagnostics (LABEL-USING; rules unchanged)
        diag = {}
        C0 = Z['C0']; op = C0 >= 0
        if bench == 'processbench':
            lab = Cd.lab; w = Cd.y_ans; ow = op & w
            diag['D1_opened_wrong'] = dict(n_wrong=int(w.sum()), n_opened_wrong=int(ow.sum()), C0_lt_gold=float(np.mean(C0[ow] < lab[ow])),
                                           C0_eq_gold=float(np.mean(C0[ow] == lab[ow])), C0_gt_gold=float(np.mean(C0[ow] > lab[ow])))
            d2 = {}
            for v in VARS:
                r = Z[f'rep_{v}']; ch = ow & (r != C0); dist = C0 - r; row = {}
                for nm, lo, hi in (('d1', 1, 1), ('d2', 2, 2), ('d3plus', 3, 999)):
                    mm = ch & (dist >= lo) & (dist <= hi)
                    row[nm] = dict(n=int(mm.sum()), gains=int(np.sum(r[mm] == lab[mm])), losses=int(np.sum(C0[mm] == lab[mm])))
                row['all'] = dict(n=int(ch.sum()), gains=int(np.sum(r[ch] == lab[ch])), losses=int(np.sum(C0[ch] == lab[ch])),
                                  changed_clean_opened=int(np.sum(op & ~w & (r != C0))))
                d2[v] = row
            diag['D2_changes_opened_wrong'] = d2
            hit = lambda r: float(np.mean(r[ow] == lab[ow]))
        else:
            err, keep = Cd.err, Cd.keep; fK = Z['flagsC']; fe = first_err(err, Cd.off); w = Cd.y_ans; ow = op & w
            d3 = dict(ruleC_kept_flag_on_error_keep=float(err[fK & keep].mean()), ruleC_kept_flag_on_error_all=float(err[fK].mean()),
                      step_error_rate_keep=float(err[keep].mean()))
            for v in VARS:
                add = Z[f'flags_{v}'] & ~fK
                d3[v] = dict(added=int(add.sum()), added_on_error_keep=float(err[add & keep].mean()) if (add & keep).any() else None,
                             added_in_keep=int((add & keep).sum()), added_on_error_all=float(err[add].mean()))
            d3['first_flag_is_first_error_wrong'] = {a: float(np.mean(L.pb_predict(arms[a], Cd.off)[w] == fe[w])) for a in ('no_gate', 'rule_C') + VARS}
            diag['D3_prmbench_flags'] = d3
            diag['D1_opened_wrong'] = dict(n_wrong=int(w.sum()), n_opened_wrong=int(ow.sum()), C0_lt_first=float(np.mean(C0[ow] < fe[ow])),
                                           C0_eq_first=float(np.mean(C0[ow] == fe[ow])), C0_gt_first=float(np.mean(C0[ow] > fe[ow])))
            d2 = {}
            for v in VARS:
                r = Z[f'rep_{v}']; ch = ow & (r != C0)
                d2[v] = dict(n=int(ch.sum()), gains=int(np.sum(r[ch] == fe[ch])), losses=int(np.sum(C0[ch] == fe[ch])))
            diag['D2_changes_opened_wrong_first_error'] = d2
            hit = lambda r: float(np.mean(r[ow] == fe[ow]))
        h0 = hit(C0)
        diag['D4_synthetic_vs_real'] = {v: dict(real_d_hit_opened_wrong=100 * (hit(Z[f'rep_{v}']) - h0), real_hit_C0=100 * h0,
                                                synthetic_d_hit={f'{V}|{a}': LF[bench]['synthetic'][V]['cells'][f'{v}|{a}']['d_hit']
                                                                 for V in ('V3', 'V4') for a in ('none', 'gap_ge_k', 'surv_ge_k', 'par_closed')})
                                        for v in VARS}
        R[bench]['diagnostics_LABEL_USING_post_eval'] = diag
    # ---------------- promising criterion (brief, pre-declared)
    prom = {}
    for v in VARS:
        pb = R['processbench']['arms'][v]['vs']['rule_C']['F1']; pr = R['prmbench']['arms'][v]['vs']['rule_C']['PRMScore']
        prom[v] = dict(pb_ci_lo_gt_0=bool(pb['ci'][0] > 0), prmb_delta_ge_m020=bool(pr['delta'] >= -.20), prmb_ci_hi_gt_0=bool(pr['ci'][1] > 0))
        prom[v]['promising'] = all(prom[v].values())
    R['promising'] = prom
    R['seconds'] = round(time.time() - t0, 1)
    json.dump(RA.rnd(R, 4), open(f'{OUT}/EVAL.json', 'w'), indent=1)
    # console summary
    for bench in ('processbench', 'prmbench'):
        key = R[bench]['metric']; A = R[bench]['arms']
        print('==', bench)
        for a, d in A.items():
            line = f'  {a:8s} {key} {d[key]:.4f} {np.round(d[key + "_ci"], 2).tolist()} zero {d["zero_flag_share"]:.4f}'
            if bench == 'processbench':
                line += f' err {d["err_acc"]:.4f} clean {d["clean_acc"]:.4f} subsets ' + ' '.join(f'{s[:4]} {d["per_subset"][s]["F1"]:.2f}' for s in SUBS)
            if 'vs' in d:
                for ref in ('rule_C', 'no_gate'):
                    x = d['vs'][ref][key]; line += f' | vs {ref} {x["delta"]:+.4f} {np.round(x["ci"], 3).tolist()} bonf {np.round(x["bonferroni_9833"], 3).tolist()}'
                if bench == 'processbench':
                    x = d['vs']['rule_C']['err_acc']; line += f' | err vs C {x["delta"]:+.4f} {np.round(x["ci"], 3).tolist()}'
            print(line)
        print('  diag', json.dumps(RA.rnd(R[bench]['diagnostics_LABEL_USING_post_eval'], 4)))
    print('promising', prom, 'seconds', R['seconds'])


if __name__ == '__main__':
    main()
