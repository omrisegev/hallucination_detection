"""C4.U on telemetry only, representation R0 (C4U-T16-R0), against TELE16, PRMBench. Design: PROTOCOL.md (written
before the run). Labels are read only to score.

New arms per (possibly resampled) cell: TELE16 (stored N16 = R0, L-SML, GAP), C4U-T16-R0 rank + GAP (decomposition)
and C4U-T16-R0 (TELE16's own L-SML fit, then every C4.U stage via c4u_tele16/run.py:c4u_core(prm=False)).
Paired context from Step 516 on the same draws (read from ../c4u_tele16/cells): C4U-T16 (R1), C4.U, AUTO+GAP.

Parity (asserted): TELE16 PRMScore == review_after_stage4/papers_cmp TELE16+GAP; C4U-T16-R0's score and partition ==
rr_common.lsml(Z16, mean); TELE16 refit and fixed-fit values == Step 516's stored TELE16 on every row (same draws).

python run.py --smoke                      one cell, full data + 2 refit draws, writes nothing
python run.py [--B 1000] [--workers 14]    4 PRMBench cells -> cells/*.npz, RESULTS.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent
RR = HERE.parent
sys.path.insert(0, str(RR))


def _imp(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


T = _imp('c4u_tele16_run', RR / 'c4u_tele16/run.py')                  # Step 516 (read only): c4u_core, loaders
RB, S8, E, C = T.RB, T.S8, T.E, T.C
OLD_DIR = RR / 'c4u_tele16/cells'
PRMS = T.PRMS
ARMS = ['TELE16', 'C4U-T16-R0 rank+GAP', 'C4U-T16-R0']
OLD_ARMS = ['C4U-T16', 'C4.U', 'AUTO+GAP']                             # Step 516 arms, same draws (asserted)
ALL = ARMS + OLD_ARMS
NEW_T, OLD_T = {'C4U-T16-R0', 'C4U-T16-R0 rank+GAP'}, {'C4U-T16'}      # NaN on a draw where the recipe fails
CONTRASTS = [('C4U-T16-R0', 'TELE16'),                                  # primary
             ('C4U-T16-R0 rank+GAP', 'TELE16'), ('C4U-T16-R0', 'C4U-T16-R0 rank+GAP'),
             ('C4U-T16-R0', 'C4U-T16'), ('C4U-T16-R0', 'C4.U'), ('C4U-T16-R0', 'AUTO+GAP')]


def fit_r0(off, Z16):
    """TELE16 and C4U-T16-R0 on one (possibly resampled) cell. Both use the same L-SML fit of the 16 R0 channels."""
    cc = SimpleNamespace(off=off)
    st, dt = S8.fit(Z16)                                                       # TELE16 exactly as Step 513
    g = np.asarray(dt['c'], int)
    flip = bool(np.corrcoef(st, Z16.mean(1))[0, 1] < 0)                       # C4U-T16 orients s by the channel mean
    s0 = -st if flip else st
    out = {'TELE16': (st, S8.gap_flags(cc, st))}
    d = dict(K=len(np.unique(g[g >= 0])), g=g.astype(np.int16), orient_mismatch=flip, fail=False, s0=s0)
    try:
        r = T.c4u_core(off, Z16, s0, g, {}, prm=False)
        out['C4U-T16-R0'] = (r['rank'], r['flags'])
        out['C4U-T16-R0 rank+GAP'] = (r['rank'], S8.gap_flags(cc, r['rank']))
        d.update(prev=r['prevalence'], sign=r['sign'].astype(np.int8), n_pos=r['n_pos'], agree_max_abs=r['agree_max_abs'],
                 neg_lw=int((r['lw'] <= 0).sum()), r=r)
    except T.RecipeFailure:
        d.update(fail=True, prev=np.nan, sign=np.zeros(16, np.int8), n_pos=-1, agree_max_abs=False, neg_lw=-1, r=None)
    return out, d


def task(args):
    key, rows = args                                                           # key: prmbench|<prm>|R0
    t0 = time.time(); bench, prm, _ = key.split('|')
    c, ans_eval, _X18, _ab, wk, Z16, Wa = RB.load(bench, prm, 'R1')            # Z16 (N16 = R0) does not depend on rep
    nA = len(ARMS)
    res = dict(rows=np.asarray(rows), auc=np.full((len(rows), nA), np.nan), prm=np.full((len(rows), nA), np.nan),
               K=np.zeros(len(rows), int), ari=np.zeros(len(rows)), fail=np.zeros(len(rows), bool),
               orient_mismatch=np.zeros(len(rows), bool), prev=np.zeros(len(rows)), sign=[],
               n_pos=np.zeros(len(rows), int), agree_max_abs=np.zeros(len(rows), bool), neg_lw=np.zeros(len(rows), int),
               copy_flag_mismatch=np.zeros((len(rows), nA), int))
    F_none = np.zeros(c.off[-1], bool)
    Cempty = E.counts_by_answer(c, F_none) - RB.step_counts(c.err.astype(bool), c.keep.astype(bool), F_none, c.off)
    assert not Cempty.any()                                                    # PRMBench: no empty steps
    out0, d0 = fit_r0(c.off, Z16)
    g_full = d0['g']
    for r_i, b in enumerate(rows):
        if b == 0:
            idx, off_b, rep_a, out, d = np.arange(c.off[-1]), c.off, np.arange(len(c.off) - 1), out0, d0
            s_ref, g_ref, _ = C.lsml(Z16, Z16.mean(1))
            assert np.array_equal(s_ref, d['s0']) and np.array_equal(g_ref, d['g']), f'L-SML parity {key}'
        else:
            idx, off_b, rep_a = RB.resample_index(c.off, Wa[b].astype(int))
            out, d = fit_r0(off_b, Z16[idx])
        for j, a in enumerate(ARMS):
            if a not in out:
                continue
            rank_b, F_b = out[a]
            F_f = np.zeros(c.off[-1], bool); F_f[idx] = F_b
            res['copy_flag_mismatch'][r_i, j] = int((F_f[idx] != F_b).sum())
            res['auc'][r_i, j], res['prm'][r_i, j] = RB.draw_stats(c, ans_eval, wk, idx, off_b, rep_a, Cempty, rank_b, F_b)
        res['K'][r_i] = d['K']; res['ari'][r_i] = adjusted_rand_score(g_full, d['g']); res['fail'][r_i] = d['fail']
        res['orient_mismatch'][r_i] = d['orient_mismatch']; res['prev'][r_i] = d['prev']; res['sign'].append(d['sign'])
        res['n_pos'][r_i] = d['n_pos']; res['agree_max_abs'][r_i] = d['agree_max_abs']; res['neg_lw'][r_i] = d['neg_lw']
    res['sign'] = np.array(res['sign'])
    if 0 in rows:
        sts = {a: RB.stat_rows(c, ans_eval, wk, *out0[a]) for a in ARMS}
        fx = {a: RB.weighted(c, sts[a], Wa) for a in ARMS}
        res['fixed_auc'] = np.column_stack([fx[a][0] for a in ARMS]); res['fixed_prm'] = np.column_stack([fx[a][1] for a in ARMS])
        i0 = list(rows).index(0)
        for a in ARMS:
            assert abs(res['prm'][i0, ARMS.index(a)] - S8.point(c, sts[a])['gap_prmscore']) < 1e-12, f'point {key} {a}'
        ref = T.REF_PC[key.replace('|R0', '|R1')]['methods']['TELE16+GAP']['prmscore']
        assert abs(res['prm'][i0, 0] - ref) < 1e-6, f'papers_cmp TELE16 {key}'
        res['full'] = full_diagnostics(c, ans_eval, out0, d0)
    res['sec'] = time.time() - t0
    return key, res


def full_diagnostics(c, ans_eval, out0, d0):
    """Full-data description. Label-free unless the key starts with 'label_'."""
    r = d0['r']
    D = dict(K=d0['K'], fail=bool(d0['fail']), orient_mismatch=bool(d0['orient_mismatch']),
             partition=d0['g'].astype(int).tolist())
    if r is not None:
        D.update(groups=[g.tolist() for g in r['groups']], weights=[np.round(w, 4).tolist() for w in r['weights']],
                 sign=r['sign'].astype(int).tolist(), lw=np.round(r['lw'], 4).tolist(), prevalence=r['prevalence'],
                 n_pos=r['n_pos'], m=r['m'], agree_max_abs=r['agree_max_abs'], cross_anchor=int(r['anchor']))
    keep, err, off = c.keep.astype(bool), c.err.astype(bool), c.off
    ka = keep[off[:-1]] & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1])
    D['label_true_prevalence'] = float(err[keep].mean())
    for a in ARMS:
        F = out0[a][1]
        kf = np.add.reduceat((F & keep).astype(int), off[:-1])
        D[f'label_flags_per_error|{a}'] = float(kf[ka].sum() / tk[ka].sum())
        D[f'zero_flag_share|{a}'] = float((kf[ka] == 0).mean())
    return D


def attach_old(key, R):
    """Append Step 516's arms on the same draws; assert the draws are the same through TELE16."""
    old = np.load(OLD_DIR / (key.replace('|R0', '|R1').replace('|', '__') + '.npz'))
    oa = list(old['arms']); rows = R['rows']
    assert np.array_equal(old['rows'][rows], rows)
    for m in ('prm', 'auc'):
        assert np.allclose(old[m][rows, oa.index('TELE16')], R[m][:, 0], rtol=0, atol=1e-12), f'draws differ {key} {m}'
        if 'fixed_' + m in R:
            assert np.allclose(old['fixed_' + m][:, oa.index('TELE16')], R['fixed_' + m][:, 0], rtol=0, atol=1e-12)
    cols = [oa.index(a) for a in OLD_ARMS]
    R['prm'] = np.column_stack([R['prm'], old['prm'][rows][:, cols]])
    R['auc'] = np.column_stack([R['auc'], old['auc'][rows][:, cols]])
    if 'fixed_prm' in R:
        R['fixed_prm'] = np.column_stack([R['fixed_prm'], old['fixed_prm'][:, cols]])
        R['fixed_auc'] = np.column_stack([R['fixed_auc'], old['fixed_auc'][:, cols]])
    R['fail_old'] = old['fail'][rows]
    return R


def summarize(cellres, B):
    S = {}
    for key, R in cellres.items():
        o = S[key] = {'B': int(B), 'arms': {}, 'contrasts': {}, 'stability': {}, 'full': R['full']}
        for j, a in enumerate(ALL):
            o['arms'][a] = {m: dict(point=float(R[m][0, j]), refit_sd=float(np.nanstd(R[m][1:, j])),
                                    fixed_ci=np.quantile(R['fixed_' + m][1:, j], [.025, .975]).tolist()) for m in ('prm', 'auc')}
        for a, b in CONTRASTS:
            ia, ib = ALL.index(a), ALL.index(b); co = o['contrasts'][f'{a} - {b}'] = {}
            ok = np.ones(len(R['rows']) - 1, bool)
            if {a, b} & NEW_T:
                ok &= ~R['fail'][1:]
            if {a, b} & OLD_T:
                ok &= ~R['fail_old'][1:]
            for m in ('prm', 'auc'):
                dr = R[m][:, ia] - R[m][:, ib]; df = R['fixed_' + m][:, ia] - R['fixed_' + m][:, ib]
                drr = dr[1:][ok]
                rci = [float(np.quantile(drr, .025)), float(np.quantile(drr, .975))]
                fci = [float(np.quantile(df[1:], .025)), float(np.quantile(df[1:], .975))]
                co[m] = dict(point=float(dr[0]), refit_ci=rci, refit_mean=float(drr.mean()), refit_n=int(len(drr)),
                             fixed_ci=fci, sig_loss=bool(rci[1] < 0), sig_gain=bool(rci[0] > 0))
        st = o['stability']; ok = ~R['fail'][1:]
        st['fail_draws'] = int(R['fail'][1:].sum())
        st['orient_mismatch_draws'] = int(R['orient_mismatch'][1:].sum())
        st['copy_flag_mismatch_total'] = int(R['copy_flag_mismatch'].sum())
        st['K_full'] = int(R['K'][0]); st['K_share_equal'] = float((R['K'][1:] == R['K'][0]).mean())
        st['K_counts'] = {int(k): int(v) for k, v in zip(*np.unique(R['K'][1:], return_counts=True))}
        st['ari_median'] = float(np.median(R['ari'][1:])); st['ari_share_1'] = float((R['ari'][1:] > 1 - 1e-12).mean())
        st['sign_agree'] = (R['sign'][1:][ok] == R['sign'][0]).mean(0).round(3).tolist()
        st['prev_q'] = np.nanquantile(R['prev'][1:], [.025, .5, .975]).round(4).tolist()
        st['majority_all_positive_share'] = float((R['n_pos'][1:][ok] == R['K'][1:][ok]).mean())
        st['agree_max_abs_share'] = float(R['agree_max_abs'][1:][ok].mean())
        st['neg_lw_share'] = float((R['neg_lw'][1:][ok] > 0).mean())
    return S


def report(S):
    for key, o in S.items():
        st = o['stability']
        print(key, 'K', st['K_full'], 'K same', st['K_share_equal'], 'ARI med', st['ari_median'], 'fail', st['fail_draws'],
              'orient mism', st['orient_mismatch_draws'], 'copy mism', st['copy_flag_mismatch_total'], flush=True)
        for arm in ALL:
            print(f"   {arm:20s} PRMScore {o['arms'][arm]['prm']['point']:.2f} within {o['arms'][arm]['auc']['point']:.4f}")
        for nm, co in o['contrasts'].items():
            m = co['prm']; u = co['auc']
            print(f"   {nm:38s} {m['point']:+.2f} fixed {np.round(m['fixed_ci'], 2)} refit {np.round(m['refit_ci'], 2)}"
                  f"{' LOSS' if m['sig_loss'] else ''}{' GAIN' if m['sig_gain'] else ''} | within {u['point']:+.4f}"
                  f" refit {np.round(u['refit_ci'], 4)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000); ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--chunks', type=int, default=8); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        key, res = task(('prmbench|qwen_prm_7b|R0', [0, 1, 2]))
        R = attach_old(key, {k: v for k, v in res.items()})
        for j, arm in enumerate(ALL):
            print(f'{arm:20s} PRMScore {R["prm"][0, j]:.4f} within {R["auc"][0, j]:.4f} | draws {np.round(R["prm"][1:, j], 2)}')
        print(json.dumps(res['full'], default=float)[:1500])
        print(f'smoke OK (nothing written) {res["sec"]:.0f}s'); return
    keys = [f'prmbench|{p}|R0' for p in PRMS]
    rows = np.arange(a.B + 1); parts = np.array_split(rows, a.chunks)
    tasks = [(k, part.tolist()) for k in keys for part in parts]
    t0 = time.time(); got = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, res in ex.map(task, tasks):
            got.setdefault(key, []).append(res)
            print(f'{key} rows {res["rows"][0]}-{res["rows"][-1]} {res["sec"]:.0f}s', flush=True)
    cellres = {}
    cat = ('rows', 'auc', 'prm', 'K', 'ari', 'fail', 'orient_mismatch', 'prev', 'sign', 'n_pos', 'agree_max_abs',
           'neg_lw', 'copy_flag_mismatch')
    for key, ps in got.items():
        ps.sort(key=lambda r: r['rows'][0])
        R = {k: np.concatenate([p[k] for p in ps]) for k in cat}
        assert np.array_equal(R['rows'], rows)
        R['fixed_auc'], R['fixed_prm'], R['full'] = ps[0]['fixed_auc'], ps[0]['fixed_prm'], ps[0]['full']
        assert np.allclose(R['prm'][0], R['fixed_prm'][0], equal_nan=True)
        cellres[key] = attach_old(key, R)
    S = summarize(cellres, a.B)
    report(S)
    (HERE / 'cells').mkdir(exist_ok=True)
    for key, R in cellres.items():
        np.savez_compressed(HERE / 'cells' / (key.replace('|', '__') + '.npz'), arms=np.array(ALL),
                            **{k: v for k, v in R.items() if k != 'full'})
    (HERE / 'RESULTS.json').write_text(json.dumps(dict(summary=S, arms=ALL, contrasts=CONTRASTS, B=a.B,
                                                       sec=time.time() - t0), indent=1, default=float))
    print(f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
