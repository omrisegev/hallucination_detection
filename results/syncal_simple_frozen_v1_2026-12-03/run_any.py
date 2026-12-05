"""SynCal-corrected-simple-v1, stages 3-5 on ANY set of STEPS tables (one dataset, one scoring model). Reads no label.

This driver implements the frozen procedure of RECIPE.md and RUNBOOK section 3 on a new dataset. It is not a new variant:
on the two dev benchmarks it must reproduce PARAMS_<bench>.npz (every array bitwise) and both TAU values to 1e-12
(`--acceptance`). The frozen files (simple.py, recipe.py, calibrate.py, build_params.py, PARAMS_*.npz) are not changed.

Inputs (all label-free):
  STEPS_C      real answers (STEPS format: uids, offsets, nonempty, stats [S,11,4], step5 [S,5], digit_active [S,3],
               ntok, info with gate PASS)
  STEPS_V3/V4  the synthetic variants, with SIDECAR_V3/V4.jsonl (uid, parent_uid, k = 1-based changed step; 'skip' rows
               are ignored), as built by results/ssl_one_experiment_v1/make_variants_v34.py
Stage 3  fit on the dataset's own C answers:
         SynCal head weights weights1 (GAP) and weights2 (L-SML, Phase.fit_maps), RankGauss references, the
         position table of the three surprise channels, and the L-SML weights of the corrected global score G.
         SynCal's own threshold (PARAMS 'tau') is calibrated on the synthetic pairs (ssl_drop_energy_js run.calibrate).
Stage 4  TAU of the simple recipe on the synthetic pairs (calibrate.py, unchanged rule).
Stage 5  apply: ProcessBench-type target -> first step with G > TAU (-1 = none), in ORIGINAL step indices;
         PRMBench-type target -> every step with GAP and G > TAU.

Pseudo-metric domains (the only generalization): ProcessBench average F1 is a macro over subsets. With
--subset-mode prefix the subset of a pair is its parent uid up to the last '-' (the dev rule); if those subsets are the
four ProcessBench subsets, ssl_lib.pb_metrics is used unchanged. With --subset-mode single every pair is one subset.

Run:
  python -B results/syncal_simple_frozen_v1_2026-12-03/run_any.py --acceptance
  python -B results/syncal_simple_frozen_v1_2026-12-03/run_any.py --target processbench --name vppo \
      --steps-c STEPS_vppo_C.npz --steps-v3 STEPS_vppo_V3.npz --steps-v4 STEPS_vppo_V4.npz \
      --sidecar-v3 SIDECAR_vppo_V3.jsonl --sidecar-v4 SIDECAR_vppo_V4.jsonl --subset-mode single --out DIR
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import audit  # noqa: E402

audit.install()
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import simple as S  # noqa: E402  (imports the frozen CGCP recipe as S.F)

F = S.F
SNAP = ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/replay/snapshot'
os.environ['HD_ROOT'] = str(SNAP)
sys.path.insert(0, str(SNAP / 'results/ssl_one_experiment_v1'))
import ssl_lib as L  # noqa: E402  (the frozen snapshot: L-SML, pb_metrics, prmscore)

assert Path(L.FU.__file__).resolve() == SNAP / 'spectral_utils/fusion_utils.py'
BETAS = np.round(np.arange(0, 1.0001, .01), 2)
DEV = dict(
    c=ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/replay/dev_inputs/steps/STEPS_{b}_C.npz',
    v=ROOT / 'results/ssl_drop_energy_js_dev_v1_2026-11-26/inputs/steps/STEPS_{b}_{v}.npz',
    sc=ROOT / 'results/ssl_drop_energy_js_dev_v1_2026-11-26/inputs/inputs/SIDECAR_{b}_{v}.jsonl')
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_steps(path):
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z['info']))
        assert info['gate']['status'] == 'PASS', (str(path), info['gate'])
        return dict(uids=z['uids'].astype(str), offsets=z['offsets'].astype(np.int64),
                    nonempty=z['nonempty'].astype(bool), stats=z['stats'], step5=z['step5'],
                    digit_active=z['digit_active'], ntok=z['ntok'])


def read_sidecar(path):
    with open(path, encoding='utf-8') as handle:
        return {s['uid']: s for s in map(json.loads, handle) if 'skip' not in s}


def make_pool(target, f):
    """F.pool over all answers of a STEPS table (ProcessBench-type drops empty steps, PRMBench-type keeps them)."""
    return F.pool(target, f['offsets'], f['nonempty'], f['stats'], f['step5'], f['digit_active'])


# ------------------------------------------------------------------ stage 3: fit on the dataset's own answers
def fit_maps(x1, x2):
    """phase1.fit_maps(x1, x2, 'lsml') of ssl_synthetic_readout_dev_v1_2026-11-27 (SynCal's two L-SML heads)."""
    s1, w1, m1 = L.lsml_linear(x1)
    s2, w2, m2 = L.lsml_linear(x2)
    sign = 1. if np.corrcoef(s1, s2)[0, 1] >= 0 else -1.
    s2 *= sign
    w2 *= sign
    return [s1, s2], [w1, w2], [m1, m2]


def stage3(c):
    raw, act, off = F.readout(c), c['act'], c['off']
    (s1, s2), (w1, w2), (m1, m2) = fit_maps(F.r0_cols(raw, act, off), F.rankgauss(raw, act, F.rankgauss_refs(raw, act)))
    refs0 = F.rankgauss_refs(raw, act)
    table = F.position_table(raw, off)
    corrected = F.center_trio(raw, off, table)
    refsc = F.rankgauss_refs(corrected, act)
    (_, s2c), (_, w2c), (_, m2c) = fit_maps(F.r0_cols(corrected, act, off), F.rankgauss(corrected, act, refsc))
    linear = F.rankgauss(corrected, act, refsc) @ w2c
    rel = float(np.abs(linear - s2c).max() / np.abs(s2c).max())
    assert rel < 1e-8, rel
    return dict(raw=raw, weights1=np.asarray(w1, float), weights2=np.asarray(w2, float),
                weights_corrected=np.asarray(w2c, float), table=table, refs0=refs0, refsc=refsc,
                fit=dict(head1=m1, head2=m2, corrected=m2c, linear_map_rel_error=rel))


# ------------------------------------------------------------------ stage 4: synthetic pairs and the two thresholds
def prefix_pool(target, items):
    """Concatenated prefixes (rows a..a+k) of (pool, answer, k) items; realized_z re-standardized within each prefix
    (phase1.readout(prefix=True), top10)."""
    p = dict(bench=target)
    for name in ('hard', 'step5', 'act', 'nonempty'):
        p[name] = np.concatenate([q[name][q['off'][j]:q['off'][j] + k + 1] for q, j, k in items])
    p['off'] = np.r_[0, np.cumsum([k + 1 for _, _, k in items])].astype(int)
    raw = F.readout(p)
    for a, b in zip(p['off'][:-1], p['off'][1:]):
        v = raw[a:b, 11]
        m = np.isfinite(v)
        if m.any():
            mu, sd = v[m].mean(), v[m].std()
            raw[a:b, 11] = np.where(m, (v - mu) / sd if sd > 1e-12 else 0, v)
    assert np.isfinite(raw).all()
    return p, raw


def local_index(offsets, keep_rows, j, k1):
    """Original 1-based step k1 of answer j -> index among the kept steps (ssl_data.load_pool), -1 if dropped."""
    a, b = offsets[j], offsets[j + 1]
    m = keep_rows[a:b]
    loc = np.full(b - a, -1)
    loc[m] = np.arange(m.sum())
    return int(loc[k1 - 1])


def pair_pools(target, c, c_uids, variants, subset_mode):
    """ssl_drop_energy_js build_synthetic / phase1.pair_pools: V3 then V4, each in its STEPS row order."""
    pos = {u: j for j, u in enumerate(c_uids)}
    nc = np.diff(c['off'])
    items_c, items_w, parents, ks, families = [], [], [], [], []
    counts = {}
    for family, (f, sc) in variants.items():
        keep_rows = f['nonempty'] if target == 'processbench' else np.ones(len(f['nonempty']), bool)
        v = make_pool(target, f)
        nv = np.diff(v['off'])
        stats = dict(rows=len(f['uids']), in_sidecar=0, k_dropped=0, misaligned=0, k_lt1=0, used=0)
        for j, u in enumerate(f['uids']):
            if u not in sc:
                continue
            stats['in_sidecar'] += 1
            k = local_index(f['offsets'], keep_rows, j, int(sc[u]['k']))
            if k < 0:
                stats['k_dropped'] += 1
                continue
            parent = str(sc[u]['parent_uid'])
            if parent not in pos or nc[pos[parent]] != nv[j]:
                stats['misaligned'] += 1
                continue
            if k < 1:
                stats['k_lt1'] += 1
                continue
            items_c.append((c, pos[parent], k))
            items_w.append((v, j, k))
            parents.append(parent)
            ks.append(k)
            families.append(family)
            stats['used'] += 1
        counts[family] = stats
    assert ks, 'no synthetic pair'
    pc, rc = prefix_pool(target, items_c)
    pw, rw = prefix_pool(target, items_w)
    n = len(ks)
    parent = np.tile(parents, 2)
    sub = (np.array([u.rsplit('-', 1)[0] for u in parent]) if subset_mode == 'prefix'
           else np.full(2 * n, 'all'))
    meta = dict(n_pairs=n, off=np.r_[0, np.cumsum(np.r_[np.array(ks) + 1, np.array(ks) + 1])].astype(np.int64),
                kerr=np.r_[np.full(n, -1), ks], parent=parent, family=np.tile(families, 2), sub=sub)
    return np.r_[rc, rw], np.r_[pc['act'], pw['act']].astype(bool), meta, counts


def pb_average_f1(pred, kerr, sub):
    if set(np.unique(sub)) == set(L.SUBSETS):
        return L.pb_metrics(pred, kerr, sub)['average F1']
    f1 = []
    for s in sorted(set(sub)):                # the same per-subset formula as ssl_lib.pb_metrics
        e = (sub == s) & (kerr != -1)
        k = (sub == s) & (kerr == -1)
        ea = 100 * float((pred[e] == kerr[e]).mean())
        ca = 100 * float((pred[k] == -1).mean())
        f1.append(2 * ea * ca / (ea + ca) if ea + ca else 0.)
    return float(np.mean(f1))


def pseudo_metric(target, flags, meta):
    off, kerr = meta['off'], meta['kerr']
    if target == 'processbench':
        return pb_average_f1(L.pb_predict(flags, off), kerr, meta['sub'])
    err = np.zeros(off[-1], bool)
    w = kerr >= 0
    err[off[:-1][w] + kerr[w]] = True
    return L.prmscore(err, flags, np.ones(off[-1], bool), off)


def beta_search(target, ref, flags_at, meta):
    """(1-beta) quantile of ref, beta 0..1 by .01; max pseudo-metric, ties to the larger beta."""
    curve = []
    for b in BETAS:
        t = -np.inf if b >= 1 else (ref.max() if b <= 0 else np.quantile(ref, 1 - b))
        curve.append(pseudo_metric(target, flags_at(t), meta))
    curve = np.array(curve)
    best = float(BETAS[np.flatnonzero(curve >= curve.max() - 1e-12)].max())
    tau = -np.inf if best >= 1 else (float(ref.max()) if best <= 0 else float(np.quantile(ref, 1 - best)))
    return dict(beta=best, tau=tau, pseudo_metric_max=float(curve.max()), n_reference_steps=int(len(ref)),
                curve=[float(x) for x in curve])


def stage4(target, fit, rp, ap, meta):
    offp, n = meta['off'], meta['n_pairs']
    clean = np.zeros(offp[-1], bool)
    clean[:offp[n]] = True
    # SynCal's own threshold (PARAMS 'tau'): ssl_drop_energy_js run.calibrate on the original global score.
    gap = F.gap_flags(F.r0_cols(rp, ap, offp) @ fit['weights1'], offp)
    s2 = F.rankgauss(rp, ap, fit['refs0']) @ fit['weights2']
    syncal = beta_search(target, s2[clean & gap], lambda t: gap & (s2 > t), meta)
    # The simple recipe's TAU: calibrate.py on G.
    g = F.rankgauss(F.center_trio(rp, offp, fit['table']), ap, fit['refsc']) @ fit['weights_corrected']
    ref = g[clean] if target == 'processbench' else g[clean & gap]
    simple = beta_search(target, ref, lambda t: S.rule(target, g, gap, t), meta)
    return syncal, simple


# ------------------------------------------------------------------ outputs
def params_arrays(target, fit, syncal_tau):
    """The exact array set of build_params.py."""
    arrays = dict(bench=np.array(target), tau=np.array(float(syncal_tau)), weights1=fit['weights1'],
                  weights2=fit['weights2'], weights_corrected=fit['weights_corrected'])
    for name in F.TRIO:
        values, present = np.zeros(F.CAP + 1), np.zeros(F.CAP + 1, bool)
        for k, v in fit['table'][name].items():
            values[k], present[k] = v, True
        arrays[f'table_{name}'], arrays[f'table_{name}_present'] = values, present
    for j in range(16):
        arrays[f'ref_original_{j}'] = fit['refs0'][j]
    for name, j in F.TRIO.items():
        arrays[f'ref_corrected_{j}'] = fit['refsc'][j]
    return arrays


def stage5(target, c, c_uids, fit, tau):
    raw, act, off = fit['raw'], c['act'], c['off']
    g = F.rankgauss(F.center_trio(raw, off, fit['table']), act, fit['refsc']) @ fit['weights_corrected']
    gap = F.gap_flags(F.r0_cols(raw, act, off) @ fit['weights1'], off)
    pb_flags = g > tau
    pred = F.first_flag(pb_flags, off)
    first = np.where(pred >= 0, c['original_index'][off[:-1] + np.maximum(pred, 0)], -1)
    every = gap & (g > tau)
    return dict(score=g, gap=gap, first_error={u: int(x) for u, x in zip(c_uids, first)}, every_wrong=every,
                first_flag_rule='ProcessBench-type: first step with G > TAU' if target == 'processbench' else
                'reported for completeness; the PRMBench-type readout is every_wrong')


def run(target, name, steps_c, variants_paths, subset_mode, out=None):
    f = load_steps(steps_c)
    c = make_pool(target, f)
    fit = stage3(c)
    variants = {fam: (load_steps(p), read_sidecar(s)) for fam, (p, s) in variants_paths.items()}
    rp, ap, meta, counts = pair_pools(target, c, f['uids'], variants, subset_mode)
    syncal, simple = stage4(target, fit, rp, ap, meta)
    arrays = params_arrays(target, fit, syncal['tau'])
    applied = stage5(target, c, f['uids'], fit, simple['tau'])
    record = dict(driver='run_any.py', recipe_id=S.RECIPE_ID, target=target, name=name, subset_mode=subset_mode,
                  n_answers=len(c['off']) - 1, n_steps=int(c['off'][-1]), n_pairs=int(meta['n_pairs']),
                  pair_counts=counts, TAU=simple['tau'], beta=simple['beta'],
                  pseudo_metric_max=simple['pseudo_metric_max'], syncal_tau=syncal['tau'], syncal_beta=syncal['beta'],
                  answers_opened=int(sum(v >= 0 for v in applied['first_error'].values())),
                  every_wrong_steps=int(applied['every_wrong'].sum()),
                  fit=fit['fit'], calibration=dict(simple=simple, syncal=syncal),
                  weights_corrected=dict(zip(F.N16, np.round(fit['weights_corrected'], 6).tolist())),
                  inputs_sha256={str(p): sha(p) for p in [steps_c, *[x for pair in variants_paths.values() for x in pair]]},
                  environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        targets = [out / f'PARAMS_{name}.npz', out / f'RUN_{name}.json', out / f'FIRST_ERROR_{name}.json',
                   out / f'EVERY_WRONG_{name}.npz']
        existing = [str(t) for t in targets if t.exists()]
        assert not existing, f'refusing to overwrite {existing}'
        with targets[0].open('xb') as handle:
            np.savez_compressed(handle, **arrays)
        with targets[3].open('xb') as handle:
            np.savez_compressed(handle, uids=f['uids'], off=c['off'], original_index=c['original_index'],
                                score=applied['score'], gap=applied['gap'], flags=applied['every_wrong'])
        targets[2].write_text(json.dumps(applied['first_error'], indent=0) + '\n')
        rec = audit.report(ROOT)
        assert not rec['label_files_opened'] and not rec['label_keys_read'], rec
        record['labels_read'] = False
        record['npz_keys_read'] = rec['npz_keys_read']
        record['outputs_sha256'] = {t.name: sha(t) for t in (targets[0], targets[2], targets[3])}
        targets[1].write_text(json.dumps(record, indent=1, allow_nan=False) + '\n')
        print(f'{name}: written to {out}')
    return arrays, record, applied


TOLERANT_KEYS = ('weights1', 'weights2', 'weights_corrected', 'tau')


def outputs_identical(bench, arrays, frozen, tau_driver):
    """Apply the recipe on the dev answers end to end: driver parameters with the driver's TAU versus the frozen
    parameters with the frozen TAU (simple.TAU); compare every output."""
    f = load_steps(DEV['c'].with_name(DEV['c'].name.format(b=bench)))
    c = make_pool(bench, f)
    raw, act, off = F.readout(c), c['act'], c['off']
    res = {}
    for who, p, tau in (('driver', arrays, tau_driver), ('frozen', frozen, S.TAU[bench])):
        refsc = [p[f'ref_corrected_{j}'] if F.N16[j] in F.TRIO else p[f'ref_original_{j}'] for j in range(16)]
        table = {n: {int(k): float(p[f'table_{n}'][k]) for k in np.flatnonzero(p[f'table_{n}_present'])} for n in F.TRIO}
        g = F.rankgauss(F.center_trio(raw, off, table), act, refsc) @ p['weights_corrected']
        gap = F.gap_flags(F.r0_cols(raw, act, off) @ p['weights1'], off)
        s2 = F.rankgauss(raw, act, [p[f'ref_original_{j}'] for j in range(16)]) @ p['weights2']
        res[who] = dict(g=g, gap=gap, rule=S.rule(bench, g, gap, tau), first=F.first_flag(g > tau, off),
                        syncal=gap & (s2 > float(p['tau'])))
    d, z = res['driver'], res['frozen']
    return dict(n_steps=int(off[-1]), G_max_abs_diff=float(np.abs(d['g'] - z['g']).max()),
                gap_flags_equal=bool(np.array_equal(d['gap'], z['gap'])),
                rule_flags_equal=bool(np.array_equal(d['rule'], z['rule'])),
                first_error_predictions_equal=bool(np.array_equal(d['first'], z['first'])),
                syncal_flags_equal=bool(np.array_equal(d['syncal'], z['syncal'])))


def acceptance(out):
    S.check_cgcp()
    report = dict(check='run_any.py reproduces PARAMS_<bench>.npz and both TAU (1e-12). Strict rule: every array '
                        'bitwise. Accepted rule (Omri, 2026-12-05, option 1): weights1, weights2, weights_corrected '
                        'and SynCal tau within 1e-12 (L-SML fit, platform floating point), every other array bitwise, '
                        'TAU within 1e-12, and identical GAP, rule, first-error and SynCal outputs on dev.',
                  benchmarks={})
    ok = True
    for bench in S.BENCHES:
        variants = {v: (DEV['v'].with_name(DEV['v'].name.format(b=bench, v=v)),
                        DEV['sc'].with_name(DEV['sc'].name.format(b=bench, v=v))) for v in ('V3', 'V4')}
        arrays, record, _ = run(bench, bench, DEV['c'].with_name(DEV['c'].name.format(b=bench)), variants, 'prefix')
        frozen_path = S.CGCP / f'PARAMS_{bench}.npz'
        with np.load(frozen_path, allow_pickle=False) as z:
            frozen = {k: z[k] for k in z.files}
        diffs = {}
        for key in sorted(set(frozen) | set(arrays)):
            if key not in frozen or key not in arrays:
                diffs[key] = 'missing in ' + ('frozen' if key not in frozen else 'driver')
                continue
            a, b = np.asarray(arrays[key]), frozen[key]
            same = a.dtype == b.dtype and a.shape == b.shape and (a.tobytes() == b.tobytes())
            if not same:
                d = (float(np.max(np.abs(a.astype(float) - b.astype(float)))) if a.shape == b.shape and
                     a.dtype.kind in 'fbi' else None)
                diffs[key] = dict(dtype=[str(a.dtype), str(b.dtype)], shape=[a.shape, b.shape], max_abs_diff=d)
        tau_diff = abs(record['TAU'] - S.TAU[bench])
        strict_ok = not diffs and tau_diff <= 1e-12
        # Omri's decision 2026-12-05 (option 1): fitted weights and SynCal's tau within 1e-12, every other array
        # bitwise, TAU within 1e-12, and identical flags and predictions with driver vs frozen parameters.
        tol_ok = all(k in TOLERANT_KEYS and isinstance(d, dict) and d['max_abs_diff'] is not None and
                     d['max_abs_diff'] <= 1e-12 for k, d in diffs.items()) and tau_diff <= 1e-12
        same = outputs_identical(bench, arrays, frozen, record['TAU'])
        bench_ok = tol_ok and all(same[k] for k in same if k.endswith('_equal'))
        ok &= bench_ok
        report['benchmarks'][bench] = dict(
            status='PASS' if bench_ok else 'FAIL', strict_bitwise_status='PASS' if strict_ok else 'FAIL',
            outputs_driver_vs_frozen=same, n_arrays=len(frozen), arrays_bitwise_equal=len(frozen) - len(diffs),
            array_diffs=diffs, TAU_driver=record['TAU'], TAU_frozen=S.TAU[bench], TAU_abs_diff=tau_diff,
            beta=record['beta'], syncal_tau_driver=record['syncal_tau'], syncal_tau_frozen=float(frozen['tau']),
            n_pairs=record['n_pairs'], pair_counts=record['pair_counts'], n_answers=record['n_answers'],
            pseudo_metric_max=record['pseudo_metric_max'])
        print(bench, report['benchmarks'][bench]['status'], dict(arrays_equal=f"{len(frozen) - len(diffs)}/{len(frozen)}",
              TAU_abs_diff=tau_diff, beta=record['beta'], n_pairs=record['n_pairs']), flush=True)
        if diffs:
            print(bench, 'diffs', json.dumps(diffs, default=str)[:2000], flush=True)
    rec = audit.report(ROOT)
    assert not rec['label_files_opened'] and not rec['label_keys_read'], rec
    report['labels_read'] = False
    report['status'] = 'PASS' if ok else 'FAIL'
    report['note'] = ('PARAMS compared array by array (dtype, shape and bytes); the .npz files themselves carry zip '
                      'timestamps, so file hashes are not compared.')
    report['environment'] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    if out:
        Path(out).write_text(json.dumps(report, indent=1, allow_nan=False, default=str) + '\n')
    print('ACCEPTANCE', report['status'])
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--acceptance', action='store_true')
    ap.add_argument('--acceptance-out', default=str(HERE / 'RUN_ANY_ACCEPTANCE.json'))
    ap.add_argument('--target', choices=S.BENCHES)
    ap.add_argument('--name')
    ap.add_argument('--steps-c')
    ap.add_argument('--steps-v3')
    ap.add_argument('--steps-v4')
    ap.add_argument('--sidecar-v3')
    ap.add_argument('--sidecar-v4')
    ap.add_argument('--subset-mode', choices=('prefix', 'single'), default='single')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.acceptance:
        return acceptance(a.acceptance_out)
    assert all([a.target, a.name, a.steps_c, a.steps_v3, a.steps_v4, a.sidecar_v3, a.sidecar_v4, a.out])
    S.check_cgcp()
    run(a.target, a.name, Path(a.steps_c), {'V3': (Path(a.steps_v3), Path(a.sidecar_v3)),
                                             'V4': (Path(a.steps_v4), Path(a.sidecar_v4))}, a.subset_mode, a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
