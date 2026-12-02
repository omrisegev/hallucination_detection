"""Clean-host calibration study (PROTOCOL.md). Dev side only; no test label or metric.

  gates   reproduction gates (archived functions vs vectorized ones, frozen taus/flags/metrics, contamination,
          beta-grid ceiling). Writes GATES.json. Stops (AssertionError) on any failure.
  study   oracle arms (in-sample and cross-fitted), random controls, ceiling, label-free host rules, over-opening
          diagnostic. Requires GATES.json all PASS. Writes RESULT.json.

Run:  .venv/bin/python -B results/ssl_clean_host_calibration_v1_2026-12-02/run.py gates|study
"""
import argparse
import json
import time

import numpy as np

import lib as X
from lib import A, L, RA, Pos, Phase, G

OUT = X.HERE
SCORES = ('original', 'corrected')
N_RANDOM = 50
KCAP = 12


def known_dict(pseudo):
    syn = X.npz(X.SYN / f'{pseudo.bench}_SYNTHETIC.npz')
    syn['n_pairs'] = pseudo.n
    return syn


def selections(real, pseudo, bench):
    """Oracle host filters (label-using)."""
    lab, k, pj = real.lab, pseudo.k, pseudo.pj
    if bench == 'processbench':
        plab = lab[pj]
        clean_prefix = (plab == -1) | (plab > k)
        clean_answer = plab == -1
    else:
        off, err = real.off, real.err
        clean_prefix = np.array([not err[off[p]:off[p] + kk + 1].any() for p, kk in zip(pj, k)])
        clean_answer = lab[pj] == -1
    return dict(all=np.ones(pseudo.n, bool), clean_prefix=clean_prefix, clean_answer=clean_answer)


# ===================================================================================================== gates
def gates():
    t0 = time.time()
    out = {}
    for bench in X.BENCHES:
        real, pseudo = X.load_bench(bench); pseudo.bench = bench
        known = known_dict(pseudo)
        rec = {}
        sel = selections(real, pseudo, bench)
        n = pseudo.n
        for sc in SCORES:
            s_ps = pseudo.score[sc]; gap = pseudo.gap
            cal = X.PseudoCal(bench, pseudo, s_ps)
            # 1. archived calibrate on all pairs, and on subsets / bootstrap multiplicities, vs vectorized
            checks = []
            rng = np.random.default_rng(7)
            cases = [('all', np.arange(n)), ('clean_prefix', np.flatnonzero(sel['clean_prefix'])),
                     ('clean_answer', np.flatnonzero(sel['clean_answer'])),
                     ('random_half', np.sort(rng.choice(n, n // 2, replace=False)))]
            parents = pseudo.parent
            uq, inv = np.unique(parents, return_inverse=True)
            for d in range(3):
                draw = rng.integers(0, len(uq), len(uq))
                ids = np.concatenate([np.flatnonzero(inv == j) for j in draw])
                cases.append((f'bootstrap_{d}', ids))
            for name, ids in cases:
                q, rows = Phase.slice_pairs(known, ids)
                arch = A.calibrate(bench, gap[rows], s_ps[rows], q)
                vec = cal.single(ids)
                same = (arch['tau'] == vec['tau']) and (arch['beta'] == vec['beta']) and \
                    abs(arch['synthetic_metric'] - vec['synthetic_metric']) < 1e-12
                checks.append(dict(case=name, n_ids=int(len(ids)), archived_tau=arch['tau'], vectorized_tau=vec['tau'],
                                   archived_beta=arch['beta'], vectorized_beta=vec['beta'], equal=bool(same)))
                assert same, (bench, sc, name, arch['tau'], vec['tau'], arch['beta'], vec['beta'])
                print(bench, sc, name, 'tau', arch['tau'], 'beta', arch['beta'], 'OK', flush=True)
            rec[f'{sc}_calibrate_checks'] = checks
            # 2. the archived taus
            if sc == 'original':
                tau_all = checks[0]['archived_tau']
                assert abs(tau_all - X.TAU_ORIG[bench]) < 1e-9, (tau_all, X.TAU_ORIG[bench])
                rec['original_tau_all'] = dict(value=tau_all, expected=X.TAU_ORIG[bench], abs_diff=abs(tau_all - X.TAU_ORIG[bench]))
            else:
                arch_tau, info = G.recalibrated_tau(bench, known, gap, s_ps)       # archived Dec 2 function
                vec = cal.bootmed(np.arange(n), parents)
                print(bench, sc, 'recalibrated_tau archived', arch_tau, 'vectorized', vec['tau'], 'FREEZE', X.TAU_CORR[bench], flush=True)
                assert abs(arch_tau - X.TAU_CORR[bench]) < 1e-9 and vec['tau'] == arch_tau
                assert vec['p05'] == info['p05'] and vec['p95'] == info['p95']
                rec['corrected_tau_all'] = dict(archived=arch_tau, vectorized=vec['tau'], freeze=X.TAU_CORR[bench],
                                                abs_diff_vs_freeze=abs(arch_tau - X.TAU_CORR[bench]), p05=vec['p05'], p95=vec['p95'])
        # 3. real flags at tau_all equal the frozen flags; dev metrics
        boot = Pos.Boot(real.group, draws=X.BOOT_DRAWS, seed=X.BOOT_SEED)
        for sc, tau in (('original', X.TAU_ORIG[bench]), ('corrected', X.TAU_CORR[bench])):
            flags = real.gap & (real.score[sc] > tau)
            assert np.array_equal(flags, real.frozen[sc]), (bench, sc)
            summ, _ = X.summary(real, flags, boot)
            ev = X.RealEval(real, real.score[sc])
            assert abs(float(ev.metric(tau)[0]) - summ[X.metric_name(bench)]) < 1e-9
            rec[f'{sc}_real_at_tau_all'] = summ
            print(bench, sc, 'real at tau_all', X.rnd(summ, 4), flush=True)
        if bench == 'processbench':
            assert round(rec['original_real_at_tau_all']['F1'], 4) == 43.6362
            assert rec['corrected_real_at_tau_all']['opened'] == 1266
        else:
            assert round(rec['original_real_at_tau_all']['PRMScore'], 4) == 68.9099
        # 4. contamination and variant B
        cont = ~sel['clean_prefix']
        ffg = X.first_flag(real.gap, real.off)
        keepB = ffg[pseudo.pj] > pseudo.k
        assert np.array_equal(keepB, pseudo.keepB)
        rec['contamination'] = dict(all=float(cont.mean()), variantB=float(cont[keepB].mean()), n_variantB=int(keepB.sum()),
                                    clean_prefix_share=float(sel['clean_prefix'].mean()),
                                    clean_answer_share=float(sel['clean_answer'].mean()), n_pairs=int(n))
        expect = {'processbench': (.4832, .3253), 'prmbench': (.4882, .1555)}[bench]
        assert round(cont.mean(), 4) == expect[0] and round(cont[keepB].mean(), 4) == expect[1], rec['contamination']
        # 5. beta-grid real ceiling of the original (EVAL.json real_curve_C: first argmax)
        cal = X.PseudoCal(bench, pseudo, pseudo.score['original'])
        taus, _ = cal.taus(np.ones(n, np.int64))
        ev = X.RealEval(real, real.score['original'])
        cv = ev.metric(taus); ib = int(np.argmax(cv))
        cv_arch = [RA.score_flags(X.labels_ns(real), real.gap & (real.score['original'] > t))[X.metric_name(bench)] for t in taus]
        assert np.allclose(cv, cv_arch, atol=1e-9, rtol=0)
        rec['beta_grid_ceiling_original'] = dict(beta=float(X.GRID[ib]), tau=float(taus[ib]), value=float(cv[ib]))
        expect = {'processbench': (.46, 44.0931), 'prmbench': (.51, 69.1908)}[bench]
        assert float(X.GRID[ib]) == expect[0] and round(float(cv[ib]), 4) == expect[1], rec['beta_grid_ceiling_original']
        print(bench, 'contamination', X.rnd(rec['contamination']), 'ceiling', X.rnd(rec['beta_grid_ceiling_original']), flush=True)
        out[bench] = rec
    inputs = {str(p.relative_to(X.ROOT)): X.sha(p) for p in sorted(
        [X.REPLAY / f'{b}_dev.npz' for b in X.BENCHES] + [X.EXP / f'FROZEN_{b}_dev.npz' for b in X.BENCHES] +
        [X.RULES / f'RULES_{b}.npz' for b in X.BENCHES] + [X.DEC1 / f'{b}_PREDICTIONS.npz' for b in X.BENCHES] +
        [X.SYN / f'{b}_SYNTHETIC.npz' for b in X.BENCHES] + [X.EXP / 'FREEZE.json', X.EXP / 'run.py'])}
    res = dict(status='PASS', seconds=round(time.time() - t0, 1), inputs_sha256=inputs,
               code_sha256={f: X.sha(OUT / f) for f in ('lib.py', 'run.py', 'PROTOCOL.md')}, benchmarks=out)
    (OUT / 'GATES.json').write_text(json.dumps(X.jsonable(X.rnd(res, 10)), indent=1) + '\n')
    print('GATES PASS', round(time.time() - t0, 1), 's')


# ===================================================================================================== study
class Bench:
    def __init__(self, bench):
        self.bench = bench
        self.real, self.pseudo = X.load_bench(bench)
        self.pseudo.bench = bench
        self.n = self.pseudo.n
        self.sel = selections(self.real, self.pseudo, bench)
        self.boot = Pos.Boot(self.real.group, draws=X.BOOT_DRAWS, seed=X.BOOT_SEED)
        self.fold = X.folds(self.real, bench)                       # per answer
        self.pfold = self.fold[self.pseudo.pj]                      # per pair (parent's fold)
        self.cal = {sc: X.PseudoCal(bench, self.pseudo, self.pseudo.score[sc]) for sc in SCORES}
        self.ev = {sc: X.RealEval(self.real, self.real.score[sc]) for sc in SCORES}
        self.metric = X.metric_name(bench)
        self.cache = {}

    def proc(self, sc, ids, which='primary'):
        """Each score's own calibration procedure (primary) or the other one (secondary)."""
        ids = np.asarray(ids)
        boot = (sc == 'corrected') == (which == 'primary')
        if boot:
            r = self.cal[sc].bootmed(ids, self.pseudo.parent); r['procedure'] = 'median of 200 parent-bootstrap calibrations'
        else:
            r = self.cal[sc].single(ids); r['procedure'] = 'single calibration'
        r['n_pairs'] = int(len(ids))
        return r

    def flags(self, sc, tau):
        return self.real.gap & (self.real.score[sc] > tau)

    def flags_cross(self, sc, tau_by_fold):
        """tau_by_fold[f] = tau calibrated on fold f's pairs; applied to the answers of the other fold."""
        thr = np.where(self.fold == 0, tau_by_fold[1], tau_by_fold[0])
        return self.real.gap & (self.real.score[sc] > np.repeat(thr, np.diff(self.real.off)))

    def score(self, flags, ref=None):
        summ, sc = X.summary(self.real, flags, self.boot)
        if ref is not None:
            summ['delta_vs_ref'] = RA.diff_ci(sc, ref, self.metric)
        return summ, sc

    def fast(self, sc, tau):
        return float(self.ev[sc].metric(tau)[0]), float((self.ev[sc].M > tau).mean())

    def fast_cross(self, sc, tau_by_fold):
        flags = self.flags_cross(sc, tau_by_fold)
        if self.bench == 'processbench':
            pred = L.pb_predict(flags, self.real.off)
            v = L.pb_metrics(pred, self.real.lab, self.real.sub)['average F1']
        else:
            v = L.prmscore(self.real.err, flags, self.real.keep, self.real.off)
        return float(v), float((np.add.reduceat(flags.astype(int), self.real.off[:-1]) > 0).mean())


def random_ids(rng, pool, size):
    return np.sort(rng.choice(pool, size=size, replace=False))


def matched_ids(rng, pool, strata, target_counts):
    out = []
    for st, c in target_counts.items():
        cand = pool[strata[pool] == st]
        assert len(cand) >= c
        out.append(rng.choice(cand, size=c, replace=False))
    return np.sort(np.concatenate(out))


def spread(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), p05=float(np.quantile(v, .05)), p95=float(np.quantile(v, .95)),
                min=float(v.min()), max=float(v.max()))


def study():
    gates_rec = json.loads((OUT / 'GATES.json').read_text())
    assert gates_rec['status'] == 'PASS'
    assert gates_rec['code_sha256']['lib.py'] == X.sha(OUT / 'lib.py'), 'lib.py changed after the gates'
    t0 = time.time()
    RESULT = dict(scope='Dev only, label-using oracle diagnostics; development evidence on already-inspected data',
                  protocol_sha256=X.sha(OUT / 'PROTOCOL.md'), benchmarks={})
    for bench in X.BENCHES:
        B = Bench(bench); real, ps, n = B.real, B.pseudo, B.n
        strata = np.array([f'{f}|{s}|{min(int(kk), KCAP)}' for f, s, kk in
                           zip(ps.family, ps.sub[:n] if bench == 'processbench' else np.full(n, ''), ps.k)])
        R = dict(n_pairs=int(n), n_answers=int(real.n), n_groups=int(len(B.boot.u)),
                 fold_answers=[int((B.fold == f).sum()) for f in (0, 1)], fold_pairs=[int((B.pfold == f).sum()) for f in (0, 1)],
                 selections={k: dict(pairs=int(v.sum()), mean_prefix_len=float(np.mean(ps.k[v] + 1)),
                                     V4_share=float(np.mean(ps.family[v] == 'V4')),
                                     clean_prefix_share=float(B.sel['clean_prefix'][v].mean()))
                             for k, v in B.sel.items()}, scores={})
        if bench == 'processbench':
            for k, v in B.sel.items():
                R['selections'][k]['pairs_by_subset'] = {s: int((v & (ps.sub[:n] == s)).sum()) for s in X.SUBSETS}
        for sc in SCORES:
            print(f'--- {bench} {sc}', round(time.time() - t0, 1), flush=True)
            S = dict(procedure='single calibration' if sc == 'original' else 'median of 200 parent-bootstrap calibrations',
                     in_sample={}, cross_fitted={}, secondary_procedure_in_sample={})
            # ---------------- in-sample oracle arms
            taus = {}
            for arm in ('all', 'clean_prefix', 'clean_answer'):
                taus[arm] = B.proc(sc, np.flatnonzero(B.sel[arm]))
                sec = B.proc(sc, np.flatnonzero(B.sel[arm]), which='secondary')
                v, op = B.fast(sc, sec['tau'])
                S['secondary_procedure_in_sample'][arm] = dict(calibration=sec, metric=v, opened_share=op)
            ref_flags = B.flags(sc, taus['all']['tau'])
            ref_summ, ref_sc = B.score(ref_flags)
            assert np.array_equal(ref_flags, real.frozen[sc])
            S['in_sample']['all'] = dict(calibration=taus['all'], **ref_summ)
            for arm in ('clean_prefix', 'clean_answer'):
                summ, scr = B.score(B.flags(sc, taus[arm]['tau']), ref_sc)
                assert abs(B.fast(sc, taus[arm]['tau'])[0] - summ[B.metric]) < 1e-9
                S['in_sample'][arm] = dict(calibration=taus[arm], **summ)
                if arm == 'clean_prefix':
                    clean_sc = scr
            # random same-size controls
            size = int(B.sel['clean_prefix'].sum()); target = {}
            for st in strata[B.sel['clean_prefix']]:
                target[st] = target.get(st, 0) + 1
            for name in ('random', 'random_matched'):
                draws = []
                for d in range(N_RANDOM):
                    rng = np.random.default_rng(X.STUDY_SEED + d)
                    ids = random_ids(rng, np.arange(n), size) if name == 'random' else matched_ids(rng, np.arange(n), strata, target)
                    c = B.proc(sc, ids); v, op = B.fast(sc, c['tau'])
                    draws.append(dict(tau=c['tau'], metric=v, opened_share=op, clean_prefix_share=float(B.sel['clean_prefix'][ids].mean())))
                tmed = float(np.median([x['tau'] for x in draws]))
                summ, med_sc = B.score(B.flags(sc, tmed), ref_sc)
                summ['clean_prefix_minus_this'] = RA.diff_ci(clean_sc, med_sc, B.metric)
                cp = S['in_sample']['clean_prefix'][B.metric]
                S['in_sample'][name] = dict(pairs=size, tau=spread([x['tau'] for x in draws]),
                                            metric=spread([x['metric'] for x in draws]),
                                            opened_share=spread([x['opened_share'] for x in draws]),
                                            clean_prefix_share=spread([x['clean_prefix_share'] for x in draws]),
                                            share_of_draws_with_metric_ge_clean_prefix=float(np.mean([x['metric'] >= cp for x in draws])),
                                            at_median_tau=dict(tau=tmed, **summ), draws=draws)
                print(bench, sc, name, 'tau', X.rnd(spread([x['tau'] for x in draws]), 3), 'metric', X.rnd(spread([x['metric'] for x in draws]), 3), flush=True)
            # ceiling (exact and on the beta grid of the all-pairs reference)
            best = B.ev[sc].best()
            summ, _ = B.score(B.flags(sc, best['tau_mid']), ref_sc)
            assert abs(summ[B.metric] - best['value']) < 1e-9
            gt, _ = B.cal[sc].taus(np.ones(n, np.int64)); gv = B.ev[sc].metric(gt); ib = int(np.argmax(gv))
            S['in_sample']['ceiling'] = dict(exact_search=best, beta_grid=dict(beta=float(X.GRID[ib]), tau=float(gt[ib]), value=float(gv[ib])), **summ)
            # ---------------- cross-fitted
            ct = {}
            for arm in ('all', 'clean_prefix', 'clean_answer'):
                ct[arm] = [B.proc(sc, np.flatnonzero(B.sel[arm] & (B.pfold == f))) for f in (0, 1)]
            cref_summ, cref_sc = B.score(B.flags_cross(sc, [c['tau'] for c in ct['all']]))
            S['cross_fitted']['all'] = dict(calibration=ct['all'], **cref_summ)
            for arm in ('clean_prefix', 'clean_answer'):
                summ, scr = B.score(B.flags_cross(sc, [c['tau'] for c in ct[arm]]), cref_sc)
                S['cross_fitted'][arm] = dict(calibration=ct[arm], **summ)
                if arm == 'clean_prefix':
                    cclean_sc = scr
            for name in ('random', 'random_matched'):
                draws = []
                for d in range(N_RANDOM):
                    rng = np.random.default_rng(X.STUDY_SEED + 1000 + d)
                    tf = []
                    for f in (0, 1):
                        pool = np.flatnonzero(B.pfold == f); cp_f = B.sel['clean_prefix'] & (B.pfold == f)
                        if name == 'random':
                            ids = random_ids(rng, pool, int(cp_f.sum()))
                        else:
                            tg = {}
                            for st in strata[cp_f]:
                                tg[st] = tg.get(st, 0) + 1
                            ids = matched_ids(rng, pool, strata, tg)
                        tf.append(B.proc(sc, ids)['tau'])
                    v, op = B.fast_cross(sc, tf)
                    draws.append(dict(tau=tf, metric=v, opened_share=op))
                tmed = [float(np.median([x['tau'][f] for x in draws])) for f in (0, 1)]
                summ, med_sc = B.score(B.flags_cross(sc, tmed), cref_sc)
                summ['clean_prefix_minus_this'] = RA.diff_ci(cclean_sc, med_sc, B.metric)
                cp = S['cross_fitted']['clean_prefix'][B.metric]
                S['cross_fitted'][name] = dict(metric=spread([x['metric'] for x in draws]),
                                               opened_share=spread([x['opened_share'] for x in draws]),
                                               tau_fold0=spread([x['tau'][0] for x in draws]), tau_fold1=spread([x['tau'][1] for x in draws]),
                                               share_of_draws_with_metric_ge_clean_prefix=float(np.mean([x['metric'] >= cp for x in draws])),
                                               at_median_tau=dict(tau=tmed, **summ), draws=draws)
            # cross-fitted ceiling: exact best tau on one fold's labels, applied to the other fold
            cb = []
            for f in (0, 1):
                ev = X.RealEval(real, real.score[sc], answers=B.fold == f); cb.append(ev.best())
            summ, _ = B.score(B.flags_cross(sc, [c['tau_mid'] for c in cb]), cref_sc)
            S['cross_fitted']['ceiling'] = dict(fold_best=cb, **summ)
            # ---------------- label-free host rules (stage 1 = this score's all-pairs calibration)
            st1 = real.frozen[sc]
            ff1 = X.first_flag(st1, real.off); cnt1 = np.add.reduceat(st1.astype(int), real.off[:-1])
            ffg = X.first_flag(real.gap, real.off)
            pmax = X.seg_max(real.score[sc], np.ones(real.off[-1], bool), real.off); q33 = float(np.quantile(pmax, 1 / 3))
            k, pj = ps.k, ps.pj
            rules = {'(i) first stage-1 flag after k or none': (ff1[pj] == -1) | (ff1[pj] > k),
                     '(ii) first GAP flag after k (variant B)': ffg[pj] > k,
                     '(iii) no stage-1 flag': cnt1[pj] == 0,
                     '(iv) parent max score in lowest third': pmax[pj] <= q33}
            assert np.array_equal(rules['(ii) first GAP flag after k (variant B)'], ps.keepB)
            S['label_free_rules'] = {nm: dict(pairs=int(m.sum()), clean_prefix_share=float(B.sel['clean_prefix'][m].mean()),
                                              clean_answer_share=float(B.sel['clean_answer'][m].mean()),
                                              mean_prefix_len=float(np.mean(k[m] + 1)), V4_share=float(np.mean(ps.family[m] == 'V4')))
                                     for nm, m in rules.items()}
            S['label_free_rules']['(all pairs)'] = dict(pairs=int(n), clean_prefix_share=float(B.sel['clean_prefix'].mean()),
                                                        clean_answer_share=float(B.sel['clean_answer'].mean()),
                                                        mean_prefix_len=float(np.mean(k + 1)), V4_share=float(np.mean(ps.family == 'V4')))
            S['label_free_rules']['q33_parent_max'] = q33
            # rule (i) feasibility look: in-sample, and cross-fitted with a nested stage 1
            ids = np.flatnonzero(rules['(i) first stage-1 flag after k or none'])
            c2 = B.proc(sc, ids)
            summ, _ = B.score(B.flags(sc, c2['tau']), ref_sc)
            feas = dict(in_sample=dict(stage2_calibration=c2, **summ))
            tf, info = [], []
            for f in (0, 1):
                t1 = ct['all'][f]['tau']
                st1f = real.gap & (real.score[sc] > t1)
                ff1f = X.first_flag(st1f, real.off)
                m = ((ff1f[pj] == -1) | (ff1f[pj] > k)) & (B.pfold == f)
                c = B.proc(sc, np.flatnonzero(m)); tf.append(c['tau'])
                info.append(dict(stage1_tau=t1, pairs=int(m.sum()), clean_prefix_share=float(B.sel['clean_prefix'][m].mean()), stage2=c))
            summ, _ = B.score(B.flags_cross(sc, tf), cref_sc)
            feas['cross_fitted'] = dict(folds=info, **summ)
            S['rule_i_first_feasibility_look'] = feas
            # ---------------- over-opening diagnostic
            diag = {}
            cal = B.cal[sc]; e_ans = real.lab >= 0
            ev = B.ev[sc]
            # real full-answer scores restricted to steps 0..k of the parent (pairs with a fully clean parent)
            pos = np.arange(real.off[-1]) - np.repeat(real.off[:-1], np.diff(real.off))
            ca = np.flatnonzero(B.sel['clean_answer'])
            Bmax = np.array([X.seg_max(real.score[sc][real.off[p]:real.off[p] + kk + 1], real.gap[real.off[p]:real.off[p] + kk + 1],
                                       np.array([0, kk + 1]))[0] for p, kk in zip(pj[ca], k[ca])])
            for arm in ('all', 'clean_prefix'):
                t = S['in_sample'][arm]['calibration']['tau']
                wr_open = np.maximum(cal.hk, cal.mb) > t
                diag[arm] = dict(tau=t,
                                 real_opened_share_clean_answers=float((ev.M[~e_ans] > t).mean()),
                                 real_opened_share_error_answers=float((ev.M[e_ans] > t).mean()),
                                 pseudo_opened_share_clean_prefixes_all=float((cal.mc > t).mean()),
                                 pseudo_opened_share_clean_prefixes_truly_clean=float((cal.mc[B.sel['clean_prefix']] > t).mean()),
                                 pseudo_opened_share_clean_prefixes_contaminated=float((cal.mc[~B.sel['clean_prefix']] > t).mean()),
                                 pseudo_opened_share_wrong_prefixes=float(wr_open.mean()),
                                 clean_parent_pairs=dict(n=int(len(ca)),
                                                         A_reprocessed_prefix_opened=float((cal.mc[ca] > t).mean()),
                                                         B_real_scores_steps_0_to_k_opened=float((Bmax > t).mean()),
                                                         C_real_full_answer_opened=float((ev.M[pj[ca]] > t).mean())))
            qs = (.1, .25, .5, .75, .9)
            dist = dict(pseudo_clean_truly_clean=cal.mc[B.sel['clean_prefix']], pseudo_clean_contaminated=cal.mc[~B.sel['clean_prefix']],
                        clean_parent_prefix_reprocessed_A=cal.mc[ca], clean_parent_real_steps_0_to_k_B=Bmax,
                        clean_parent_full_answer_C=ev.M[pj[ca]], real_clean_answers=ev.M[~e_ans], real_error_answers=ev.M[e_ans])
            # order statistics (inverted_cdf), so an answer without any GAP flag (-inf) stays -inf instead of NaN
            diag['quantiles_of_max_over_GAP_flags'] = {nm: [float(np.quantile(v, q, method='inverted_cdf')) for q in qs] for nm, v in dist.items()}
            diag['quantiles_of_max_over_GAP_flags']['share_without_GAP_flag'] = {nm: float(np.mean(v == -np.inf)) for nm, v in dist.items()}
            diag['quantiles_of_max_over_GAP_flags']['quantiles'] = list(qs)
            # ADDED AFTER SEEING THE RESULTS (explanatory only): score at GAP-flagged steps by step position, real clean
            # answers (all their steps) vs truly clean pseudo-clean prefixes (local position), at this score's tau_all
            t_all = S['in_sample']['all']['calibration']['tau']
            bins = ((0, 1), (2, 3), (4, 5), (6, 8), (9, 10 ** 6))
            rc_steps = np.repeat(~e_ans, np.diff(real.off)) & real.gap
            poff = ps.off; ppos = np.arange(poff[-1]) - np.repeat(poff[:-1], np.diff(poff))
            pc_steps = np.zeros(poff[-1], bool)
            for i in np.flatnonzero(B.sel['clean_prefix']):
                pc_steps[poff[i]:poff[i + 1]] = True
            pc_steps &= ps.gap
            spos = {}
            for lo, hi in bins:
                r = rc_steps & (pos >= lo) & (pos <= hi); q = pc_steps & (ppos >= lo) & (ppos <= hi)
                rs, qs_ = real.score[sc][r], ps.score[sc][q]
                spos[f'{lo}-{hi if hi < 10 ** 6 else "end"}'] = dict(
                    real_clean_n=int(r.sum()), real_clean_median=float(np.median(rs)) if len(rs) else None,
                    real_clean_share_above_tau_all=float(np.mean(rs > t_all)) if len(rs) else None,
                    pseudo_truly_clean_n=int(q.sum()), pseudo_truly_clean_median=float(np.median(qs_)) if len(qs_) else None,
                    pseudo_truly_clean_share_above_tau_all=float(np.mean(qs_ > t_all)) if len(qs_) else None)
            diag['ADDED_AFTER_RESULTS_score_by_position_at_GAP_flags'] = dict(tau_all=t_all, bins=spos)
            diag['mean_steps'] = dict(pseudo_prefix_all=float(np.mean(k + 1)), pseudo_prefix_clean_parent=float(np.mean(k[ca] + 1)),
                                      real_answers=float(np.mean(np.diff(real.off))),
                                      real_clean_answers=float(np.mean(np.diff(real.off)[~e_ans])))
            S['over_opening_diagnostic'] = diag
            R['scores'][sc] = S
            print(bench, sc, 'done', round(time.time() - t0, 1), flush=True)
        RESULT['benchmarks'][bench] = R
    RESULT['seconds'] = round(time.time() - t0, 1)
    RESULT['code_sha256'] = {f: X.sha(OUT / f) for f in ('lib.py', 'run.py', 'PROTOCOL.md')}
    (OUT / 'RESULT.json').write_text(json.dumps(X.jsonable(X.rnd(RESULT, 6)), indent=1) + '\n')
    print('STUDY done', RESULT['seconds'], 's')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('gates', 'study'))
    a = ap.parse_args()
    gates() if a.stage == 'gates' else study()
