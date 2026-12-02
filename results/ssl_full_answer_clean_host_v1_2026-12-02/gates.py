"""Stage A gates (PROTOCOL.md). Builds the full-answer pairs (out/PAIRS_<bench>.npz) and runs gates 1-7.

Label-free except gate 5 (the real dev metric of Step 530's EXISTING full design, at its own tau, and SynCal's) and
gate 7 (the parent wrong share, an existing Step 530 number). No oracle selection, tau or metric of a new arm.
Label-free numbers of `full_all` (taus, opened shares) are reported under 'label_free_full_all'.

Run:  .venv/bin/python -B results/ssl_full_answer_clean_host_v1_2026-12-02/gates.py
"""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_full as F  # noqa: E402
from lib_full import A, L, G, X, Phase  # noqa: E402

TABLES_SHA = '3a591f2ace2596c6968ee846f7777481b60fd8cfd5fc04a5cb5c2107e906d52d'   # sealed in Dec 1 FREEZE.json


def check(cond, msg, log):
    log.append(('PASS ' if cond else 'FAIL ') + msg)
    print(log[-1], flush=True)
    assert cond, msg


def opened_share(flags, off):
    return float((np.add.reduceat(flags.astype(int), off[:-1]) > 0).mean())


def zero_share(flags, off):
    return float((np.add.reduceat(flags.astype(int), off[:-1]) == 0).mean())


def same_cal(a, b):
    return a['beta'] == b['beta'] and a['tau'] == b['tau'] and abs(a['synthetic_metric'] - b['synthetic_metric']) < 1e-9


def main():
    t0 = time.time()
    F.OUT.mkdir(exist_ok=True)
    assert F.sha(F.BUNDLE / 'frozen/token_level/TABLES.json') == TABLES_SHA
    res = dict(scope='Stage A gates; dev only; labelled numbers only for existing arms (gates 5 and 7)',
               protocol_sha256=F.sha(F.HERE / 'PROTOCOL.md'),
               code_sha256={f: F.sha(F.HERE / f) for f in ('lib_full.py', 'gates.py')}, benchmarks={})
    with TemporaryDirectory(dir=F.HERE, prefix='_tmp_') as tmp:
        _, transform = F.Pos.load_transforms(F.BUNDLE / 'code.zip', Path(tmp))
        for bench in F.BENCHES:
            log, rec = [], {}
            real = F.real_dev(bench)
            z = real.z
            heads = F.Heads(real, transform)
            # ---------------------------------------------------------------- gate 3: real side
            gap, s = heads(real.raw, real.act, real.off)
            check(np.array_equal(gap, real.gap), 'g3 GAP flags recomputed = frozen gap', log)
            d_o = float(np.abs(s['original'] - real.score['original']).max())
            d_c = float(np.abs(s['corrected'] - real.score['corrected']).max())
            check(d_o < 1e-9 and d_c < 1e-9, f'g3 scores recomputed = frozen (max abs {d_o:.1e} / {d_c:.1e})', log)
            check(np.array_equal(real.gap & (real.score['original'] > F.TAU_ORIG[bench]), real.frozen['original']),
                  'g3 gap & (original > SynCal tau) = syncal_frozen', log)
            check(np.array_equal(real.gap & (real.score['corrected'] > F.TAU_CORR[bench]), real.frozen['corrected']),
                  'g3 gap & (corrected > recalibrated tau) = corrected_global_recalibrated', log)
            rec['g3'] = dict(heads.checks, original_maxabs=d_o, corrected_maxabs=d_c)
            # ---------------------------------------------------------------- gates 1-2: prefix incumbent taus
            known = A.load_npz(A.HERE / f'{bench}_SYNTHETIC.npz')
            archive = A.load_npz(A.REF / f'RULES_{bench}.npz')
            known['n_pairs'] = len(known['kerr']) // 2
            gp = L.gap_flags(L.r0_cols(known['raw'], known['act'], known['off']) @ z['weights1'], known['off'])
            sp = heads.rg0(known['raw'], known['act']) @ z['weights2']
            check(np.array_equal(gp, archive['pseudo_flags']) and np.allclose(sp, archive['pseudo_sg'], atol=1e-9, rtol=0),
                  'g1 prefix pseudo GAP / score = RULES pseudo_flags / pseudo_sg', log)
            c1 = A.calibrate(bench, gp, sp, known)
            check(abs(c1['tau'] - F.TAU_ORIG[bench]) < 1e-10, f"g1 SynCal tau (archived path) = {c1['tau']!r}", log)
            pp = F.prefix_pseudo(bench, real)
            pcal = {sc: X.PseudoCal(bench, pp, pp.score[sc]) for sc in F.SCORES}
            v1 = pcal['original'].single(np.arange(pp.n))
            check(v1['tau'] == c1['tau'] and v1['beta'] == c1['beta'], 'g1 X.PseudoCal.single = archived', log)
            pseudo_global = pp.score['corrected']
            t2, info2 = G.recalibrated_tau(bench, known, archive['pseudo_flags'].astype(bool), pseudo_global)
            check(abs(t2 - F.TAU_CORR[bench]) < 1e-10, f'g2 corrected recalibrated tau (archived path) = {t2!r}', log)
            v2 = pcal['corrected'].bootmed(np.arange(pp.n), pp.parent)
            check(v2['tau'] == t2, 'g2 X.PseudoCal.bootmed = archived', log)
            rec['g1'] = dict(tau=c1['tau'], beta=c1['beta'], pseudo=c1['synthetic_metric'])
            rec['g2'] = dict(tau=t2, **info2)
            # ---------------------------------------------------------------- gate 4: pairs (asserts inside)
            P = F.build_pairs(real, heads)
            np.savez_compressed(F.OUT / f'PAIRS_{bench}.npz', **P)
            pairs = F.pairs_ns(P)
            n = pairs.n
            check(n == F.STEP530_FULL[bench]['n_pairs'], f'g4 {n} pairs in the archived order; child length = parent', log)
            rec['g4'] = dict(n_pairs=n, unique_parents=int(len(np.unique(pairs.parent))),
                             by_family={f: int((pairs.fam == f).sum()) for f in ('V3', 'V4')},
                             n_steps_mean=float(pairs.n_steps.mean()), k_mean=float(pairs.k.mean()),
                             pairs_sha256=F.sha(F.OUT / f'PAIRS_{bench}.npz'))
            # ---------------------------------------------------------------- gate 5: Step 530 full design
            ref = F.STEP530_FULL[bench]
            kerr = np.r_[np.full(n, -1), pairs.k]
            hp = dict(n_pairs=n, off=P['hist_off'], kerr=kerr, sub=np.r_[pairs.sub, pairs.sub])
            ch = A.calibrate(bench, P['hist_gap'], P['hist_original'], hp)
            fl_h = real.gap & (real.score['original'] > ch['tau'])
            got = dict(beta=ch['beta'], tau=round(ch['tau'], 4), pseudo=round(ch['synthetic_metric'], 3),
                       zero_flag_share=round(zero_share(fl_h, real.off), 4),
                       keep_share=round(float(fl_h.sum() / real.gap.sum()), 4))
            exp = {k: ref[k] for k in got}
            check(got == exp, f'g5 Step 530 full design (historical path) {got} = {exp}', log)
            pf, gf, sf = F.full_layout(real, pairs, 'original')
            nc = pf['off'][n]
            hist_vs_real = dict(clean_gap_equal=bool(np.array_equal(P['hist_gap'][:nc], gf[:nc])),
                                clean_score_maxabs=float(np.abs(P['hist_original'][:nc] - sf[:nc]).max()),
                                wrong_gap_equal=bool(np.array_equal(P['hist_gap'][nc:], gf[nc:])),
                                wrong_score_maxabs=float(np.abs(P['hist_original'][nc:] - sf[nc:]).max()))
            cp = A.calibrate(bench, gf, sf, pf)
            rec['g5'] = dict(historical=dict(ch, **got), primary_path=dict(beta=cp['beta'], tau=cp['tau'],
                             pseudo=cp['synthetic_metric']), primary_equals_historical=bool(same_cal(cp, ch)),
                             historical_vs_primary_arrays=hist_vs_real)
            print('  primary path', rec['g5']['primary_path'], 'equal:', rec['g5']['primary_equals_historical'],
                  hist_vs_real, flush=True)
            # labelled parity, existing arms only
            lab = F.dev_labels(real)
            if bench == 'processbench':
                metric = lambda fl: L.pb_metrics(L.pb_predict(fl, lab.off), lab.lab, lab.sub)['average F1']  # noqa: E731
            else:
                metric = lambda fl: L.prmscore(lab.err, fl, lab.keep, lab.off)  # noqa: E731
            m_h = metric(fl_h)
            m_syn = metric(real.frozen['original'])
            check(round(m_h, 3) == ref['real'], f'g5 real dev metric at the Step 530 full tau = {m_h:.4f} (EVAL.json {ref["real"]})', log)
            check(round(m_syn, 4) == F.SYNCAL_REAL[bench], f'g5 SynCal real dev metric = {m_syn:.4f}', log)
            rec['g5'].update(real_metric_historical_tau=m_h, real_metric_syncal=m_syn)
            if rec['g5']['primary_equals_historical']:
                rec['g5']['real_metric_primary_tau'] = m_h
            # ---------------------------------------------------------------- gate 7: contamination (existing number)
            wrong_any = np.add.reduceat(lab.err.astype(int), lab.off[:-1]) > 0
            if bench == 'processbench':
                parent_wrong = lab.lab[pairs.pj] >= 0
            else:
                parent_wrong = wrong_any[pairs.pj]
                check(np.array_equal(wrong_any, lab.lab >= 0), 'g7 PRMB lab == -1 <=> no err step', log)
            share = float(parent_wrong.mean())
            check(round(share, 4) == ref['parent_wrong_share'], f'g7 parent wrong share {share:.4f}', log)
            rec['g7'] = dict(parent_wrong_share=share)
            del lab, parent_wrong, wrong_any, metric
            # ---------------------------------------------------------------- gate 6: FullCal = reference
            rng = np.random.default_rng(7)
            uniq, inv = np.unique(pairs.parent, return_inverse=True)
            g6 = []
            for sc in F.SCORES:
                pf, gf, sf = F.full_layout(real, pairs, sc)
                for conv in (('a', 'b') if bench == 'prmbench' else ('a',)):
                    fc = F.FullCal(bench, real, pairs, sc, conv)
                    cases = [('all', np.arange(n))]
                    for i in range(5):
                        cases.append((f'subset{i}', np.sort(rng.choice(n, size=n // 3, replace=False))))
                    for i in range(5):
                        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
                        cases.append((f'boot{i}', np.repeat(np.arange(n), cnt[inv])))
                    for name, ids in cases:
                        q, rows = Phase.slice_pairs(pf, ids)
                        r = F.calibrate_ref(bench, gf[rows], sf[rows], q, conv)
                        v = fc.single(ids)
                        ok = same_cal(r, v)
                        g6.append(dict(score=sc, conv=conv, case=name, ref_tau=r['tau'], ref_beta=r['beta'],
                                       vec_tau=v['tau'], vec_beta=v['beta'], ok=ok))
                        check(ok, f'g6 FullCal = reference [{sc}, conv {conv}, {name}] tau {v["tau"]:.6f} beta {v["beta"]}', log)
                if sc == 'corrected':
                    fc = F.FullCal(bench, real, pairs, sc, 'a')
                    tb, ib = G.recalibrated_tau(bench, pf, gf, sf)
                    vb = fc.bootmed(np.arange(n), pairs.parent)
                    check(vb['tau'] == tb, f'g6 FullCal.bootmed = G.recalibrated_tau on the full layout ({tb:.6f})', log)
                    g6.append(dict(score=sc, conv='a', case='bootmed_200', ref_tau=tb, vec_tau=vb['tau'], ok=True,
                                   ref_p05=ib['p05'], ref_p95=ib['p95']))
            rec['g6'] = g6
            # ---------------------------------------------------------------- label-free numbers of full_all
            lf = {}
            for sc in F.SCORES:
                for conv in (('a', 'b') if bench == 'prmbench' else ('a',)):
                    fc = F.FullCal(bench, real, pairs, sc, conv)
                    c_single = fc.single(np.arange(n))
                    c_boot = fc.bootmed(np.arange(n), pairs.parent)
                    prim = c_single if sc == 'original' else c_boot
                    fl = real.gap & (real.score[sc] > prim['tau'])
                    lf[f'{sc}_conv_{conv}'] = dict(primary_procedure='single' if sc == 'original' else 'bootstrap median',
                                                   single=c_single, bootstrap_median=c_boot, opened_share=opened_share(fl, real.off),
                                                   keep_share=float(fl.sum() / real.gap.sum()))
                inc = real.frozen[sc]
                lf[f'{sc}_prefix_incumbent'] = dict(tau=F.TAU_ORIG[bench] if sc == 'original' else F.TAU_CORR[bench],
                                                    opened_share=opened_share(inc, real.off),
                                                    keep_share=float(inc.sum() / real.gap.sum()))
            strata, edges = F.length_strata(pairs)
            fold = F.folds(real)
            pfold = fold[pairs.pj]
            rec['label_free_full_all'] = lf
            rec['design_facts'] = dict(length_quintile_edges=edges.tolist(), n_strata=int(len(np.unique(strata))),
                                       fold_answers=[int((fold == f).sum()) for f in (0, 1)],
                                       fold_pairs=[int((pfold == f).sum()) for f in (0, 1)])
            print(bench, 'label-free full_all', json.dumps(F.rnd(lf, 4)), flush=True)
            rec['log'] = log
            rec['seconds'] = round(time.time() - t0, 1)
            res['benchmarks'][bench] = rec
    res['status'] = 'PASS'
    res['seconds'] = round(time.time() - t0, 1)
    F.save_json(F.HERE / 'GATES.json', res)
    print('GATES PASS', res['seconds'], 's', flush=True)


if __name__ == '__main__':
    main()
