"""Stage B (PROTOCOL.md): oracle full-answer clean hosts vs all pairs, random same-size controls, the prefix incumbent
and the label-optimal ceiling, cross-fitted (primary) and in-sample; descriptive questions; Stage B2 only where the
oracle passes. Dev only. Requires GATES.json PASS with unchanged code, and the AMENDMENT_1.json chain (PROTOCOL.md
Amendment 1: the secondary control random_matched_k and the composition descriptives).

  .venv/bin/python -B results/ssl_full_answer_clean_host_v1_2026-12-02/study.py --dry
      Every code path with SYNTHETIC labels (seeded random, never the real ones), few draws. Tests the
      infrastructure only; numbers are meaningless; writes logs/DRY_RUN.json. Allowed before Stage B approval.
  .venv/bin/python -B results/ssl_full_answer_clean_host_v1_2026-12-02/study.py --real
      Stage B with the real dev labels. Only after the orchestrator approves Stage B. Writes RESULT.json.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_full as F  # noqa: E402
from lib_full import L, RA, X  # noqa: E402

N_RANDOM = 50
CONTROLS = ('random', 'random_matched', 'random_matched_k')
COMP_KEYS = ('truly_clean_share', 'k_le1_share', 'median_k_over_n')


def k_strata(pairs):
    """Amendment 1 strata (label-free): family | PB subset | quintile of the child's first-error step k over the pairs.
    Edges np.quantile(k, [.2, .4, .6, .8]), duplicate edges merged (np.unique), searchsorted 'left'."""
    edges = np.unique(np.quantile(pairs.k, [.2, .4, .6, .8]))
    q = np.searchsorted(edges, pairs.k, side='left')
    sub = pairs.sub if pairs.sub[0] != 'prmbench' else np.full(pairs.n, '')
    return np.array([f'{f}|{s}|{int(b)}' for f, s, b in zip(pairs.fam, sub, q)]), edges


def synthetic_labels(real, seed=12345):
    """Dry-run labels: random, independent of the data. PB: clean with prob .4, else a uniform first error.
    PRMB: erroneous with prob .8, first error uniform, later steps erroneous with prob .3; every step kept."""
    rng = np.random.default_rng(seed)
    n = np.diff(real.off)
    out = SimpleNamespace(**vars(real))
    if real.bench == 'processbench':
        out.lab = np.where(rng.random(real.n) < .4, -1, (rng.random(real.n) * n).astype(int))
        out.err = np.zeros(real.off[-1], bool)
        out.keep = np.ones(real.off[-1], bool)
    else:
        err = np.zeros(real.off[-1], bool)
        for j, (a, b) in enumerate(zip(real.off[:-1], real.off[1:])):
            if rng.random() < .8:
                f = int(rng.integers(0, b - a))
                err[a + f] = True
                err[a + f + 1:b] = rng.random(b - a - f - 1) < .3
        out.err, out.keep = err, np.ones(real.off[-1], bool)
        out.lab = np.array([int(np.flatnonzero(err[a:b])[0]) if err[a:b].any() else -1
                            for a, b in zip(real.off[:-1], real.off[1:])])
    return out


def contrast(a, b, metric):
    d = a['_boot'][metric] - b['_boot'][metric]
    ci = L.ci(d)
    share = float(np.mean(d[1:] <= 0))
    return dict(delta=float(d[0]), ci=ci, share_le0=share, strict=bool(ci[0] > 0), one_sided=bool(share < .05))


def spread(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), p05=float(np.quantile(v, .05)), p95=float(np.quantile(v, .95)),
                min=float(v.min()), max=float(v.max()))


class Bench:
    def __init__(self, bench, dry, recal_draws):
        self.bench, self.dry, self.draws = bench, dry, recal_draws
        real = F.real_dev(bench)
        self.real = synthetic_labels(real) if dry else F.dev_labels(real)
        P = F.npz(F.OUT / f'PAIRS_{bench}.npz')
        self.pairs = pr = F.pairs_ns(P)
        self.n = pr.n
        lab = self.real.lab
        self.sel = dict(all=np.ones(self.n, bool), clean=lab[pr.pj] == -1)
        self.boot = F.Pos.Boot(self.real.group, draws=F.BOOT_DRAWS, seed=F.BOOT_SEED)
        self.fold = F.folds(self.real)
        self.pfold = self.fold[pr.pj]
        self.strata_len, self.edges = F.length_strata(pr)
        self.strata_k, self.kedges = k_strata(pr)
        self.strata = dict(random_matched=self.strata_len, random_matched_k=self.strata_k)
        self.cal = {(sc, cv): F.FullCal(bench, self.real, pr, sc, cv) for sc in F.SCORES
                    for cv in (('a', 'b') if bench == 'prmbench' else ('a',))}
        self.pp = F.prefix_pseudo(bench, self.real)
        self.ppfold = self.fold[self.pp.pj]
        self.pcal = {sc: X.PseudoCal(bench, self.pp, self.pp.score[sc]) for sc in F.SCORES}
        self.ev = {sc: X.RealEval(self.real, self.real.score[sc]) for sc in F.SCORES}
        self.metric = X.metric_name(bench)

    # ------------------------------------------------------------------ calibration procedures
    def proc(self, sc, ids, conv='a', which='primary'):
        ids = np.asarray(ids)
        boot = (sc == 'corrected') == (which == 'primary')
        c = self.cal[sc, conv]
        r = c.bootmed(ids, self.pairs.parent, self.draws) if boot else c.single(ids)
        r['procedure'] = 'median of parent-bootstrap calibrations' if boot else 'single calibration'
        r['n_pairs'] = int(len(ids))
        return r

    def proc_prefix(self, sc, ids):
        c = self.pcal[sc]
        return c.bootmed(ids, self.pp.parent, self.draws)['tau'] if sc == 'corrected' else c.single(ids)['tau']

    # ------------------------------------------------------------------ real-dev evaluation
    def flags(self, sc, tau):
        return self.real.gap & (self.real.score[sc] > tau)

    def flags_cross(self, sc, tau_by_fold):
        thr = np.where(self.fold == 0, tau_by_fold[1], tau_by_fold[0])
        return self.real.gap & (self.real.score[sc] > np.repeat(thr, np.diff(self.real.off)))

    def score(self, flags):
        summ, sc = X.summary(self.real, flags, self.boot)
        opened = np.add.reduceat(flags.astype(int), self.real.off[:-1]) > 0
        e = self.real.lab >= 0
        summ.update(opened_share_clean=float(opened[~e].mean()), opened_share_error=float(opened[e].mean()))
        return summ, sc

    def fast(self, sc, tau):
        return float(self.ev[sc].metric(tau)[0]), float((self.ev[sc].M > tau).mean())

    def fast_cross(self, sc, tau_by_fold):
        fl = self.flags_cross(sc, tau_by_fold)
        if self.bench == 'processbench':
            v = L.pb_metrics(L.pb_predict(fl, self.real.off), self.real.lab, self.real.sub)['average F1']
        else:
            v = L.prmscore(self.real.err, fl, self.real.keep, self.real.off)
        return float(v), float((np.add.reduceat(fl.astype(int), self.real.off[:-1]) > 0).mean())

    # ------------------------------------------------------------------ random controls
    def draw(self, rng, pool, kind, target_mask):
        if kind == 'random':
            return np.sort(rng.choice(pool, size=int(target_mask.sum()), replace=False))
        strata = self.strata[kind]
        out = []
        for st in np.unique(strata[target_mask]):
            c = int((strata[target_mask] == st).sum())
            cand = pool[strata[pool] == st]
            assert len(cand) >= c
            out.append(rng.choice(cand, size=c, replace=False))
        ids = np.sort(np.concatenate(out))
        assert len(ids) == int(target_mask.sum()) and len(np.unique(ids)) == len(ids)
        return ids

    # ------------------------------------------------------------------ composition (Amendment 1, label-using)
    def composition(self, ids):
        ids = np.asarray(ids)
        pr = self.pairs
        return dict(truly_clean_share=float(self.sel['clean'][ids].mean()), k_le1_share=float((pr.k[ids] <= 1).mean()),
                    median_k_over_n=float(np.median(pr.k[ids] / pr.n_steps[ids])), n_pairs=int(len(ids)))


def run_score(B, sc, n_random):
    bench, n, metric = B.bench, B.n, B.metric
    S = dict(procedure='single calibration' if sc == 'original' else 'median of parent-bootstrap calibrations')
    # =========================================================== cross-fitted (primary)
    C = {}
    tau = {arm: [B.proc(sc, np.flatnonzero(B.sel[arm] & (B.pfold == f))) for f in (0, 1)] for arm in ('all', 'clean')}
    for arm in ('all', 'clean'):
        summ, scr = B.score(B.flags_cross(sc, [t['tau'] for t in tau[arm]]))
        C[f'full_{arm}'] = dict(calibration=tau[arm], **summ)
        C[f'_sc_{arm}'] = scr
    pt = [B.proc_prefix(sc, np.flatnonzero(B.ppfold == f)) for f in (0, 1)]
    summ, C['_sc_prefix'] = B.score(B.flags_cross(sc, pt))
    C['prefix_incumbent'] = dict(tau=pt, **summ)
    cb = [X.RealEval(B.real, B.real.score[sc], answers=B.fold == f).best() for f in (0, 1)]
    summ, C['_sc_ceiling'] = B.score(B.flags_cross(sc, [c['tau_mid'] for c in cb]))
    C['ceiling'] = dict(fold_best=cb, **summ)
    C['composition'] = {f'full_{arm}': B.composition(np.concatenate([np.flatnonzero(B.sel[arm] & (B.pfold == f))
                                                                     for f in (0, 1)])) for arm in ('clean', 'all')}
    for kind in CONTROLS:
        draws = []
        for d in range(n_random):
            rng = np.random.default_rng(F.STUDY_SEED + 1000 + d)
            tf, sel = [], []
            for f in (0, 1):
                pool = np.flatnonzero(B.pfold == f)
                ids = B.draw(rng, pool, kind, B.sel['clean'] & (B.pfold == f))
                sel.append(ids)
                tf.append(B.proc(sc, ids)['tau'])
            v, op = B.fast_cross(sc, tf)
            draws.append(dict(tau=tf, metric=v, opened_share=op, composition=B.composition(np.concatenate(sel))))
        tmed = [float(np.median([x['tau'][f] for x in draws])) for f in (0, 1)]
        summ, C[f'_sc_{kind}'] = B.score(B.flags_cross(sc, tmed))
        comp = {key: spread([x['composition'][key] for x in draws]) for key in COMP_KEYS}
        C['composition'][kind] = comp
        C[kind] = dict(metric=spread([x['metric'] for x in draws]), opened_share=spread([x['opened_share'] for x in draws]),
                       tau_fold0=spread([x['tau'][0] for x in draws]), tau_fold1=spread([x['tau'][1] for x in draws]),
                       share_of_draws_ge_clean=float(np.mean([x['metric'] >= C['full_clean'][metric] for x in draws])),
                       composition=comp, at_median_tau=dict(tau=tmed, **summ), draws=draws)
    # =========================================================== in-sample (secondary)
    I = {}
    for arm in ('all', 'clean'):
        cal = B.proc(sc, np.flatnonzero(B.sel[arm]))
        sec = B.proc(sc, np.flatnonzero(B.sel[arm]), which='secondary')
        summ, I[f'_sc_{arm}'] = B.score(B.flags(sc, cal['tau']))
        assert abs(B.fast(sc, cal['tau'])[0] - summ[metric]) < 1e-9
        v, op = B.fast(sc, sec['tau'])
        I[f'full_{arm}'] = dict(calibration=cal, secondary_procedure=dict(calibration=sec, metric=v, opened_share=op), **summ)
    t_inc = F.TAU_ORIG[bench] if sc == 'original' else F.TAU_CORR[bench]
    fl_inc = B.flags(sc, t_inc)
    assert np.array_equal(fl_inc, B.real.frozen[sc])
    summ, I['_sc_prefix'] = B.score(fl_inc)
    I['prefix_incumbent'] = dict(tau=t_inc, **summ)
    best = B.ev[sc].best()
    summ, I['_sc_ceiling'] = B.score(B.flags(sc, best['tau_mid']))
    assert abs(summ[metric] - best['value']) < 1e-9
    gt, _ = B.cal[sc, 'a'].taus(np.ones(n, np.int64)); gv = B.ev[sc].metric(gt); ib = int(np.argmax(gv))
    I['ceiling'] = dict(exact_search=best, beta_grid_full_all=dict(beta=float(F.GRID[ib]), tau=float(gt[ib]), value=float(gv[ib])),
                        **summ)
    I['composition'] = {f'full_{arm}': B.composition(np.flatnonzero(B.sel[arm])) for arm in ('clean', 'all')}
    for kind in CONTROLS:
        draws = []
        for d in range(n_random):
            rng = np.random.default_rng(F.STUDY_SEED + d)
            ids = B.draw(rng, np.arange(n), kind, B.sel['clean'])
            c = B.proc(sc, ids); v, op = B.fast(sc, c['tau'])
            draws.append(dict(tau=c['tau'], metric=v, opened_share=op, composition=B.composition(ids)))
        tmed = float(np.median([x['tau'] for x in draws]))
        summ, I[f'_sc_{kind}'] = B.score(B.flags(sc, tmed))
        comp = {key: spread([x['composition'][key] for x in draws]) for key in COMP_KEYS}
        I['composition'][kind] = comp
        I[kind] = dict(tau=spread([x['tau'] for x in draws]), metric=spread([x['metric'] for x in draws]),
                       opened_share=spread([x['opened_share'] for x in draws]),
                       share_of_draws_ge_clean=float(np.mean([x['metric'] >= I['full_clean'][metric] for x in draws])),
                       composition=comp, at_median_tau=dict(tau=tmed, **summ), draws=draws)
    # =========================================================== contrasts and the value criterion (per mode)
    for M in (C, I):
        M['contrasts'] = {
            'a_full_clean_minus_full_all': contrast(M['_sc_clean'], M['_sc_all'], metric),
            'c_full_clean_minus_median_random': contrast(M['_sc_clean'], M['_sc_random'], metric),
            'full_clean_minus_median_random_matched': contrast(M['_sc_clean'], M['_sc_random_matched'], metric),
            'full_clean_minus_median_random_matched_k': contrast(M['_sc_clean'], M['_sc_random_matched_k'], metric),
            'full_all_minus_prefix_incumbent': contrast(M['_sc_all'], M['_sc_prefix'], metric),
            'full_clean_minus_prefix_incumbent': contrast(M['_sc_clean'], M['_sc_prefix'], metric),
            'ceiling_minus_full_all': contrast(M['_sc_ceiling'], M['_sc_all'], metric),
            'ceiling_minus_prefix_incumbent': contrast(M['_sc_ceiling'], M['_sc_prefix'], metric)}
        b_ok = bool(M['full_clean'][metric] > M['random']['metric']['p95'])
        ca, cc = M['contrasts']['a_full_clean_minus_full_all'], M['contrasts']['c_full_clean_minus_median_random']
        M['value_criterion'] = dict(b_above_random_p95=b_ok, strict=bool(b_ok and ca['strict'] and cc['strict']),
                                    one_sided=bool(b_ok and ca['one_sided'] and cc['one_sided']))
        for key in [k for k in M if k.startswith('_sc_')]:
            M.pop(key)
    S['cross_fitted'], S['in_sample'] = C, I
    # =========================================================== PRMB convention b (secondary sensitivity)
    if bench == 'prmbench':
        Sb = {}
        for mode in ('in_sample', 'cross_fitted'):
            Sb[mode] = {}
            scs = {}
            for arm in ('all', 'clean'):
                if mode == 'in_sample':
                    cal = B.proc(sc, np.flatnonzero(B.sel[arm]), conv='b'); fl = B.flags(sc, cal['tau'])
                else:
                    cal = [B.proc(sc, np.flatnonzero(B.sel[arm] & (B.pfold == f)), conv='b') for f in (0, 1)]
                    fl = B.flags_cross(sc, [c['tau'] for c in cal])
                summ, scs[arm] = B.score(fl)
                Sb[mode][f'full_{arm}'] = dict(calibration=cal, **summ)
            Sb[mode]['full_clean_minus_full_all'] = contrast(scs['clean'], scs['all'], metric)
        S['prmb_convention_b'] = Sb
    return S


def descriptive(B, R):
    """Questions 1-3 of the protocol (label-using, descriptive)."""
    pr, real, metric = B.pairs, B.real, B.metric
    out = {}
    # 1. distance to the label optimum (in-sample) and regret (both modes)
    q1 = {}
    for sc in F.SCORES:
        I, C = R['scores'][sc]['in_sample'], R['scores'][sc]['cross_fitted']
        best = I['ceiling']['exact_search']
        q1[sc] = dict(tau_star_mid=best['tau_mid'], tau_star_plateau=[best['tau_lo'], best['tau_hi']], in_sample={}, cross_fitted={})
        for arm in ('prefix_incumbent', 'full_all', 'full_clean'):
            t = I[arm]['tau'] if arm == 'prefix_incumbent' else I[arm]['calibration']['tau']
            q1[sc]['in_sample'][arm] = dict(tau=t, tau_minus_tau_star=t - best['tau_mid'],
                                            within_plateau=bool(best['tau_lo'] <= t < best['tau_hi']),
                                            regret=I['ceiling'][metric] - I[arm][metric])
            q1[sc]['cross_fitted'][arm] = dict(regret=C['ceiling'][metric] - C[arm][metric])
    out['q1_distance_to_optimum'] = q1
    # 2. over-opening of the corrected score
    out['q2_opened_share'] = {sc: {mode: {arm: dict(all=R['scores'][sc][mode][arm]['opened_share'],
                                                    clean=R['scores'][sc][mode][arm]['opened_share_clean'],
                                                    error=R['scores'][sc][mode][arm]['opened_share_error'])
                                          for arm in ('prefix_incumbent', 'full_all', 'full_clean', 'ceiling')}
                                   for mode in ('in_sample', 'cross_fitted')} for sc in F.SCORES}
    # 3. contamination of the full-answer hosts
    lab = real.lab
    pw = lab[pr.pj] >= 0
    q = np.searchsorted(B.edges, pr.n_steps, side='left')
    fe = lab[pr.pj]
    out['q3_contamination'] = dict(
        parent_wrong_share=float(pw.mean()),
        by_family={f: float(pw[pr.fam == f].mean()) for f in ('V3', 'V4')},
        by_length_quintile={int(j): float(pw[q == j].mean()) for j in np.unique(q)},
        child_real_first_error_before_k=float(((fe >= 0) & (fe < pr.k)).mean()),
        child_real_first_error_at_k=float((fe == pr.k).mean()),
        child_real_first_error_after_k=float((fe > pr.k).mean()),
        oracle_pairs=int(B.sel['clean'].sum()), oracle_pairs_by_fold=[int((B.sel['clean'] & (B.pfold == f)).sum()) for f in (0, 1)])
    return out


def stage_b2(B, sc, R):
    """Label-free host rule: the parent has no stage-1 flag (stage 1 = this score's full_all calibration)."""
    pr, real = B.pairs, B.real
    mpar = F.seg_max(real.score[sc], real.gap, real.off)[pr.pj]
    out = {}
    t1 = R['in_sample']['full_all']['calibration']['tau']
    m = mpar <= t1
    c2 = B.proc(sc, np.flatnonzero(m))
    summ, _ = B.score(B.flags(sc, c2['tau']))
    out['in_sample'] = dict(stage1_tau=t1, pairs=int(m.sum()), truly_clean_share=float(B.sel['clean'][m].mean()),
                            stage2=c2, tau2_le_tau1=bool(c2['tau'] <= t1), **summ)
    t1f = [c['tau'] for c in R['cross_fitted']['full_all']['calibration']]
    c2f, info = [], []
    for f in (0, 1):
        mf = (mpar <= t1f[f]) & (B.pfold == f)
        c = B.proc(sc, np.flatnonzero(mf)); c2f.append(c)
        info.append(dict(stage1_tau=t1f[f], pairs=int(mf.sum()), truly_clean_share=float(B.sel['clean'][mf].mean()), stage2=c))
    summ, _ = B.score(B.flags_cross(sc, [c['tau'] for c in c2f]))
    out['cross_fitted'] = dict(folds=info, **summ)
    out['note'] = 'first feasibility look, not a candidate'
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--dry', action='store_true')
    g.add_argument('--real', action='store_true')
    args = ap.parse_args()
    gates = json.loads((F.HERE / 'GATES.json').read_text())
    assert gates['status'] == 'PASS'
    for f in ('lib_full.py', 'gates.py'):
        assert gates['code_sha256'][f] == F.sha(F.HERE / f), f'{f} changed after the gates'
    # Amendment 1 chain: GATES.json (unchanged) -> pre-amendment prefix of PROTOCOL.md -> amended PROTOCOL.md -> this file
    am = json.loads((F.HERE / 'AMENDMENT_1.json').read_text())
    proto = (F.HERE / 'PROTOCOL.md').read_bytes()
    assert am['old_protocol_sha256'] == gates['protocol_sha256'], 'AMENDMENT_1.json does not start from the gated protocol'
    assert hashlib.sha256(proto[:am['old_length']]).hexdigest() == am['old_protocol_sha256'], 'pre-amendment text changed'
    assert am['new_protocol_sha256'] == hashlib.sha256(proto).hexdigest(), 'PROTOCOL.md changed after Amendment 1'
    assert am['study_sha256'] == F.sha(Path(__file__)), 'study.py changed after Amendment 1'
    for bench in F.BENCHES:
        assert gates['benchmarks'][bench]['g4']['pairs_sha256'] == F.sha(F.OUT / f'PAIRS_{bench}.npz')
    t0 = time.time()
    n_random, recal = (3, 20) if args.dry else (N_RANDOM, F.RECAL_DRAWS)
    RES = dict(scope=('DRY RUN WITH SYNTHETIC LABELS: numbers are meaningless' if args.dry else
                      'Stage B: dev only, label-using oracle diagnostics; development evidence on already-inspected data'),
               protocol_sha256=F.sha(F.HERE / 'PROTOCOL.md'), gated_protocol_sha256=gates['protocol_sha256'],
               amendment_1_sha256=F.sha(F.HERE / 'AMENDMENT_1.json'), study_sha256=F.sha(Path(__file__)),
               n_random=n_random, recal_draws=recal, benchmarks={})
    for bench in F.BENCHES:
        B = Bench(bench, args.dry, recal)
        R = dict(metric=B.metric, n_pairs=B.n, n_answers=int(B.real.n), n_groups=int(len(B.boot.u)),
                 fold_answers=[int((B.fold == f).sum()) for f in (0, 1)],
                 strata=dict(length_edges=B.edges, n_length_strata=int(len(np.unique(B.strata_len))),
                             k_edges=B.kedges, n_k_strata=int(len(np.unique(B.strata_k)))), scores={})
        for sc in F.SCORES:
            print(f'--- {bench} {sc}', round(time.time() - t0, 1), flush=True)
            R['scores'][sc] = run_score(B, sc, n_random)
            vc = R['scores'][sc]['cross_fitted']['value_criterion']
            print(bench, sc, 'cross-fitted value criterion', vc, flush=True)
        R['descriptive'] = descriptive(B, R)
        R['stage_b2'] = {}
        for sc in F.SCORES:
            vc = R['scores'][sc]['cross_fitted']['value_criterion']
            if vc['strict'] or vc['one_sided'] or args.dry:        # dry run: always, to test the code path
                R['stage_b2'][sc] = stage_b2(B, sc, R['scores'][sc])
            else:
                R['stage_b2'][sc] = 'not run: the oracle did not pass the value criterion (cross-fitted)'
        RES['benchmarks'][bench] = R
    RES['seconds'] = round(time.time() - t0, 1)
    path = F.HERE / ('logs/DRY_RUN.json' if args.dry else 'RESULT.json')
    F.save_json(path, RES)
    print('written', path, RES['seconds'], 's', flush=True)


if __name__ == '__main__':
    main()
