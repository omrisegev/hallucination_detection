"""8 GAP-binarized voters (4 PRMs + 4 TELE16) on PRMBench: L-SML ensemble, references, and label-free estimation of
each voter's sensitivity/specificity, as frozen in PROTOCOL.json.

    python ensemble.py      # -> RESULTS.json, VOTERS.csv, run.log
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import csv, json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'supervised_anchor_v1')); sys.path.insert(0, str(ROOT))
import anchor as S1  # noqa: E402  (stage-8 helpers, AUTO parity gate)
from spectral_utils.binary_view_estimation import spectral_binary, dawid_skene_binary  # noqa: E402
K, S8, E = S1.K, S1.S8, S1.E
gap_flags = S8.gap_flags

PROT = json.loads((HERE / 'PROTOCOL.json').read_text())
PRMS = PROT['voters']['prms']
ANCHOR = 'PRM_qwen_prm_72b'


def main():
    src, autos, c0 = {}, {}, None
    for p in PRMS:
        c = E.load('prmbench', p)
        if c0 is None:
            c0 = c
        assert list(c.ids) == list(c0.ids) and np.array_equal(c.off, c0.off) and np.array_equal(c.err, c0.err)
        zp = E.answer_z(c.arms[K.prm_arm(c)], c.off)
        src[f'PRM_{p}'] = zp; src[f'TELE_{p}'] = c.arms['TELE_N16']
        autos[f'AUTO_{p}'], _ = S8.auto(E.channels(c, 'N16'), zp)
        _, ans_eval = K.eval_rows(c, 'prmbench')
        S1.gate(f'{p} AUTO gap_prmscore', S8.point(c, S8.stats(c, autos[f'AUTO_{p}'], ans_eval))['gap_prmscore'],
                S1.S8_REF[('prmbench', p)]['gap_prmscore'])
    c = c0; names = list(src); _, ans_eval = K.eval_rows(c, 'prmbench')
    flags = {n: gap_flags(c, s) for n, s in src.items()}
    V = np.column_stack([np.where(flags[n], 1., -1.) for n in names])
    ia = names.index(ANCHOR)

    s_l, d_l = S8.fit(V, anchor=V.mean(1))
    tb = np.mean([E.answer_z(s, c.off) for s in src.values()], axis=0)
    ds = dawid_skene_binary(V, anchor=ia)
    arms = {**src, 'LSML8': s_l, 'LSML8_TB': s_l + 1e-6 * tb, 'MAJ8': V.sum(1), 'DS8': ds['logodds'], **autos}
    st = {a: S8.stats(c, s, ans_eval) for a, s in arms.items()}
    pts = {a: S8.point(c, v) for a, v in st.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    best_voter = max(names, key=lambda n: pts[n]['gap_prmscore'])
    best_auto = max(autos, key=lambda n: pts[n]['gap_prmscore'])
    con = {f'LSML8 - {b}': S8.boot(c, st['LSML8'], st[b], Wa) for b in names + ['MAJ8', 'DS8', best_auto]}
    con.update({f'DS8 - {best_voter}': S8.boot(c, st['DS8'], st[best_voter], Wa),
                f'MAJ8 - {best_voter}': S8.boot(c, st['MAJ8'], st[best_voter], Wa)})

    err = c.err.astype(bool); keep = c.keep.astype(bool)
    def truth(f, m):
        return dict(sens=float(f[err & m].mean()), spec=float((~f[~err & m]).mean()))
    all_m = np.ones_like(err)
    ens_flags = {a: gap_flags(c, arms[a]) for a in ('LSML8', 'LSML8_TB', 'MAJ8', 'DS8', best_auto)}
    sp = spectral_binary(V, anchor=ia)
    rows = []
    for j, n in enumerate(names):
        t, tk = truth(flags[n], all_m), truth(flags[n], keep)
        rows.append(dict(voter=n, prmscore=pts[n]['gap_prmscore'], within_auc=pts[n]['within_auc'],
                         true_sens=t['sens'], true_spec=t['spec'], true_sens_noncontrol=tk['sens'], true_spec_noncontrol=tk['spec'],
                         spec_sens=float(sp['psi'][j]), spec_spec=float(sp['eta'][j]),
                         ds_sens=float(ds['psi'][j]), ds_spec=float(ds['eta'][j]),
                         lsml_group=int(np.asarray(d_l['c'])[j]), flags_per_answer=float(flags[n].sum() / len(c.ids))))
    for r in rows:
        for e in ('spec', 'ds'):
            r[f'{e}_abs_err_sens'] = abs(r[f'{e}_sens'] - r['true_sens']); r[f'{e}_abs_err_spec'] = abs(r[f'{e}_spec'] - r['true_spec'])
    ens = {a: dict(prmscore=pts[a]['gap_prmscore'], within_auc=pts[a]['within_auc'], **truth(ens_flags[a], all_m),
                   flags_per_answer=float(ens_flags[a].sum() / len(c.ids))) for a in ens_flags}
    est = {}
    for e in ('spec', 'ds'):
        ok = sum(r[f'{e}_abs_err_sens'] <= .05 and r[f'{e}_abs_err_spec'] <= .05 for r in rows)
        rho = spearmanr([(r[f'{e}_sens'] + r[f'{e}_spec']) / 2 for r in rows], [(r['true_sens'] + r['true_spec']) / 2 for r in rows]).statistic
        est[e] = dict(voters_within_05=int(ok), spearman_balacc=float(rho),
                      prevalence=float(sp['prevalence'] if e == 'spec' else ds['prevalence']))
    read = {
        'R1': con[f'LSML8 - {best_voter}']['official']['ci'][0] > 0,
        'R2': con['LSML8 - MAJ8']['official']['ci'][0] > 0,
        'R3': any(v['voters_within_05'] >= 6 for v in est.values())}
    out = dict(names=names, best_voter=best_voter, best_auto=best_auto, true_prevalence=float(err.mean()),
               lsml=dict(K=int(d_l['K']), groups=[int(g) for g in d_l['c']]),
               points=pts, contrasts=con, voters=rows, ensembles=ens, estimation=est, readings=read,
               within_class_corr=dict(error=np.corrcoef(V[err].T).round(3).tolist(), correct=np.corrcoef(V[~err].T).round(3).tolist()),
               parity=S1.PAR)
    (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1))
    with open(HERE / 'VOTERS.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['voter']:18s} PRMScore {r['prmscore']:.2f} sens {r['true_sens']:.3f} (spec-est {r['spec_sens']:.3f}, ds {r['ds_sens']:.3f}) "
              f"spec {r['true_spec']:.3f} (spec-est {r['spec_spec']:.3f}, ds {r['ds_spec']:.3f}) group {r['lsml_group']}")
    for a, v in ens.items():
        print(f"{a:18s} PRMScore {v['prmscore']:.2f} sens {v['sens']:.3f} spec {v['spec']:.3f} flags/ans {v['flags_per_answer']:.2f}")
    print(json.dumps(dict(lsml=out['lsml'], estimation=est, readings=read, true_prev=out['true_prevalence'],
                          contrasts={k: v['official'] for k, v in con.items()}), indent=1))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')
