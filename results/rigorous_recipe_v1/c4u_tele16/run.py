"""C4.U on telemetry only (C4U-T16) against TELE16, PRMBench, representation R1. Design: PROTOCOL.md (written before
the run). Labels are read only to score.

Arms per (possibly resampled) cell: TELE16 (stored N16, L-SML, GAP), TELE16-R1 (R1 channels, L-SML, GAP), C4U-T16
(all C4.U stages on the R1 channels, no PRM), C4U-T16 rank + GAP (decomposition), and as context the frozen C4.U
(with PRM) and AUTO+GAP.

Parity (asserted on the full data): c4u_core(prm=True) == frozen_c4u/c4u.py:c4u bit for bit, PRMScore == FROZEN_C4U.json;
TELE16 and AUTO+GAP PRMScore == review_after_stage4/papers_cmp/out/RESULTS.json; fixed-fit CI of C4.U - TELE16+GAP ==
refit_bootstrap/RESULTS.json (same 2000 draws).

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


FZ = _imp('frozen_c4u_mod', RR / 'frozen_c4u/c4u.py')                  # frozen recipe (read only)
RB = _imp('refit_bootstrap_mod', RR / 'refit_bootstrap/run.py')        # Step 513 resampling and scoring helpers
C, W, E, M, SC = FZ.C, FZ.W, FZ.E, FZ.M, FZ.SC
S8 = C.S8
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402

FROZEN = json.loads((RR / 'frozen_c4u/FROZEN_C4U.json').read_text())['cells']
REF_PC = RB.REF_PC
REF_RB = json.loads((RR / 'refit_bootstrap/RESULTS.json').read_text())['summary']
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
ARMS = ['TELE16', 'TELE16-R1', 'C4U-T16', 'C4U-T16 rank+GAP', 'C4.U', 'AUTO+GAP']
T_ARMS = ('C4U-T16', 'C4U-T16 rank+GAP')                                # NaN on a draw where C4U-T16 fails
CONTRASTS = [('C4U-T16', 'TELE16'),                                     # primary
             ('TELE16-R1', 'TELE16'), ('C4U-T16', 'TELE16-R1'), ('C4U-T16 rank+GAP', 'TELE16-R1'),
             ('C4U-T16', 'C4.U'), ('C4U-T16', 'AUTO+GAP'), ('C4.U', 'TELE16')]


class RecipeFailure(RuntimeError):
    pass


def tele_votes(off, X, s):
    """C4U-T16 votes (+1 = error): GAP vote of every column after orienting it by sign corr(x, s); none exempt."""
    cc = SimpleNamespace(off=off); V = np.empty(X.shape)
    for j in range(X.shape[1]):
        x = X[:, j] if np.corrcoef(X[:, j], s)[0, 1] >= 0 else -X[:, j]
        V[:, j] = np.where(S8.gap_flags(cc, x), 1., -1.)
    return V


def majority_anchor(VG):
    """Cross-group sign without a PRM (Parisi 2014 / Jaffe 2015: most classifiers better than random): orient the
    off-diagonal rank-one u of the vote covariance so most entries are positive (tie: sum > 0); anchor = largest."""
    Xc = VG - VG.mean(0); u = rank_one_offdiag(Xc.T @ Xc / len(VG), 0)
    npos = int((u > 0).sum()); m = len(u)
    sgn = -1. if (2 * npos < m or (2 * npos == m and u.sum() < 0)) else 1.
    uo = sgn * u
    return int(np.argmax(uo)), dict(n_pos=int((uo > 0).sum()), m=m, agree_max_abs=bool(uo[np.argmax(np.abs(uo))] > 0))


def c4u_core(off, X, s, g, absolute, prm):
    """C4.U stages after the L-SML fit (s, g). prm=True: the frozen rules (column 0 = zPRM never reoriented, absolute
    votes, cross anchor = the PRM group). prm=False: C4U-T16 (PROTOCOL.md changes 3-6)."""
    cc = SimpleNamespace(off=off)
    V = C.votes(SimpleNamespace(c=cc), X, s, absolute) if prm else tele_votes(off, X, s)
    sign = np.array([1. if (prm and j == 0) or np.corrcoef(X[:, j], s)[0, 1] >= 0 else -1. for j in range(X.shape[1])])
    Xo = np.column_stack([X[:, j] if sign[j] > 0 else -X[:, j] for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    ag = None; VG, XG, ws, gid = [], [], [], []
    for k in np.unique(g[g >= 0]):
        idx = np.flatnonzero(g == k); wt = np.ones(len(idx))
        if len(idx) >= 3:
            wt = np.abs(rank_one_offdiag(np.cov(Xo[:, idx].T)))
        wt = wt / wt.sum()
        if 0 in idx:
            ag = len(VG)
        VG.append(np.where(V[:, idx] @ wt > 0, 1., -1.))
        xs = Xo[:, idx] @ wt
        XG.append((xs - xs.mean()) / xs.std())
        ws.append(wt); gid.append(idx)
    if len(VG) < 3 or (prm and ag is None):
        raise RecipeFailure(f'{len(VG)} groups, PRM group {ag}')
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    if prm:
        anchor, adiag = ag, {}
    else:
        anchor, adiag = majority_anchor(VG)
    sp = M.spectral_binary(VG, anchor=anchor)
    assert prm or 2 * (sp['u'] > 0).sum() >= len(sp['u'])
    P = SC.posterior(VG, sp['psi'], sp['eta'], float(np.clip(sp['prevalence'], .01, .99)))
    lw = W.lw(sp['psi'], sp['eta'])
    rank = XG @ lw
    k = np.rint(np.add.reduceat(P, off[:-1])).astype(int)
    return dict(rank=rank, flags=E.topk_flags(rank, off, k), posterior=P, k=k, prevalence=float(sp['prevalence']),
                lw=lw, groups=gid, weights=ws, sign=sign, anchor=anchor, **adiag)


def fit_all(off, X18, ab, Z16):
    """Every arm on one cell. X18 = C4.U's R1 input; its columns 2..17 are the R1 telemetry."""
    cc = SimpleNamespace(off=off); X16 = X18[:, 2:]; out = {}
    st, _ = S8.fit(Z16); out['TELE16'] = (st, S8.gap_flags(cc, st))             # exactly Step 513's TELE16+GAP
    s1, g1, _ = C.lsml(X16, X16.mean(1))                                       # shared by TELE16-R1 and C4U-T16
    out['TELE16-R1'] = (s1, S8.gap_flags(cc, s1))
    d = dict(K=len(np.unique(g1[g1 >= 0])), g=g1.astype(np.int16), fail=False)
    try:
        r = c4u_core(off, X16, s1, g1, {}, prm=False)
        out['C4U-T16'] = (r['rank'], r['flags']); out['C4U-T16 rank+GAP'] = (r['rank'], S8.gap_flags(cc, r['rank']))
        d.update(prev=r['prevalence'], sign=r['sign'].astype(np.int8), n_pos=r['n_pos'], agree_max_abs=r['agree_max_abs'],
                 neg_lw=int((r['lw'] <= 0).sum()), r=r)
    except RecipeFailure:
        d.update(fail=True, prev=np.nan, sign=np.zeros(16, np.int8), n_pos=-1, agree_max_abs=False, neg_lw=-1, r=None)
    s18, g18, _ = C.lsml(X18, X18[:, 0])
    r18 = c4u_core(off, X18, s18, g18, ab, prm=True)
    out['C4.U'] = (r18['rank'], r18['flags']); d['prev_c4u'] = r18['prevalence']; d['r18'] = r18
    sa, _ = S8.auto(Z16, X18[:, 0]); out['AUTO+GAP'] = (sa, S8.gap_flags(cc, sa))
    return out, d


def parity_full(key, c, X18, ab, Z16, out, d):
    """Full-data parity with the frozen recipe and the stored references (asserted)."""
    ref = FZ.c4u(c, X18, ab)
    assert np.array_equal(ref['rank'], out['C4.U'][0]) and np.array_equal(ref['flags'], out['C4.U'][1]), f'C4.U parity {key}'
    s_mean, _ = S8.fit(Z16, anchor=Z16.mean(1))
    assert np.array_equal(s_mean, out['TELE16'][0]), f'TELE16 orientation (col 0 vs mean) differs {key}'
    X16 = X18[:, 2:]
    Zr = np.column_stack([E.answer_z(C.Cell(key.split('|')[1]).G16[:, j], c.off) for j in range(16)])
    assert np.array_equal(Zr, X16), f'R1 columns {key}'


def task(args):
    key, rows = args
    t0 = time.time(); bench, prm, rep = key.split('|')
    c, ans_eval, X18, ab, wk, Z16, Wa = RB.load(bench, prm, rep)
    nA = len(ARMS)
    res = dict(rows=np.asarray(rows), auc=np.full((len(rows), nA), np.nan), prm=np.full((len(rows), nA), np.nan),
               K=np.zeros(len(rows), int), ari=np.zeros(len(rows)), fail=np.zeros(len(rows), bool),
               prev=np.zeros(len(rows)), prev_c4u=np.zeros(len(rows)), sign=[], n_pos=np.zeros(len(rows), int),
               agree_max_abs=np.zeros(len(rows), bool), neg_lw=np.zeros(len(rows), int),
               copy_flag_mismatch=np.zeros((len(rows), nA), int))
    F_none = np.zeros(c.off[-1], bool)
    Cempty = E.counts_by_answer(c, F_none) - RB.step_counts(c.err.astype(bool), c.keep.astype(bool), F_none, c.off)
    assert not Cempty.any()                                                    # PRMBench: no empty steps
    out0, d0 = fit_all(c.off, X18, ab, Z16)
    g_full = d0['g']
    for r_i, b in enumerate(rows):
        if b == 0:
            idx, off_b, rep_a, out, d = np.arange(c.off[-1]), c.off, np.arange(len(c.off) - 1), out0, d0
            parity_full(key, c, X18, ab, Z16, out, d)
        else:
            idx, off_b, rep_a = RB.resample_index(c.off, Wa[b].astype(int))
            out, d = fit_all(off_b, X18[idx], {k: v[idx] for k, v in ab.items()}, Z16[idx])
        for j, a in enumerate(ARMS):
            if a not in out:
                continue
            rank_b, F_b = out[a]
            F_f = np.zeros(c.off[-1], bool); F_f[idx] = F_b
            res['copy_flag_mismatch'][r_i, j] = int((F_f[idx] != F_b).sum())
            res['auc'][r_i, j], res['prm'][r_i, j] = RB.draw_stats(c, ans_eval, wk, idx, off_b, rep_a, Cempty, rank_b, F_b)
        res['K'][r_i] = d['K']; res['ari'][r_i] = adjusted_rand_score(g_full, d['g']); res['fail'][r_i] = d['fail']
        res['prev'][r_i] = d['prev']; res['prev_c4u'][r_i] = d['prev_c4u']; res['sign'].append(d['sign'])
        res['n_pos'][r_i] = d['n_pos']; res['agree_max_abs'][r_i] = d['agree_max_abs']; res['neg_lw'][r_i] = d['neg_lw']
    res['sign'] = np.array(res['sign'])
    if 0 in rows:
        sts = {a: RB.stat_rows(c, ans_eval, wk, *out0[a]) for a in ARMS}
        fx = {a: RB.weighted(c, sts[a], Wa) for a in ARMS}
        res['fixed_auc'] = np.column_stack([fx[a][0] for a in ARMS]); res['fixed_prm'] = np.column_stack([fx[a][1] for a in ARMS])
        i0 = list(rows).index(0)
        for a in ARMS:                                                         # point parity
            assert abs(res['prm'][i0, ARMS.index(a)] - S8.point(c, sts[a])['gap_prmscore']) < 1e-12
        assert abs(res['prm'][i0, ARMS.index('C4.U')] - FROZEN[key]['prmscore']) < 1e-9, f'frozen PRMScore {key}'
        assert abs(res['auc'][i0, ARMS.index('C4.U')] - FROZEN[key]['within_auc']) < 1e-9, f'frozen within {key}'
        for a, pa in (('TELE16', 'TELE16+GAP'), ('AUTO+GAP', 'AUTO+GAP')):
            assert abs(res['prm'][i0, ARMS.index(a)] - REF_PC[key]['methods'][pa]['prmscore']) < 1e-6, f'papers_cmp {key} {a}'
        dfx = res['fixed_prm'][:, ARMS.index('C4.U')] - res['fixed_prm'][:, ARMS.index('TELE16')]
        ref_ci = REF_RB[key]['contrasts']['C4.U - TELE16+GAP']['prm']['fixed_ci']
        B_ref = REF_RB[key]['B']
        assert np.allclose([np.quantile(dfx[1:B_ref + 1], .025), np.quantile(dfx[1:B_ref + 1], .975)], ref_ci, atol=1e-9), f'CI parity {key}'
        res['full'] = full_diagnostics(c, ans_eval, out0, d0)
    res['sec'] = time.time() - t0
    return key, res


def full_diagnostics(c, ans_eval, out0, d0):
    """Full-data description. Label-free unless the key starts with 'label_'."""
    r, r18 = d0['r'], d0['r18']
    D = dict(K_T16=d0['K'], fail=bool(d0['fail']), K_C4U=len(r18['groups']), prevalence_C4U=r18['prevalence'])
    if r is not None:
        D.update(groups_T16=[g.tolist() for g in r['groups']], weights_T16=[np.round(w, 4).tolist() for w in r['weights']],
                 sign_T16=r['sign'].astype(int).tolist(), lw_T16=np.round(r['lw'], 4).tolist(),
                 prevalence_T16=r['prevalence'], n_pos=r['n_pos'], m=r['m'], agree_max_abs=r['agree_max_abs'],
                 cross_anchor=int(r['anchor']))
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


def summarize(cellres, B):
    S = {}
    for key, R in cellres.items():
        o = S[key] = {'B': int(B), 'arms': {}, 'contrasts': {}, 'stability': {}, 'full': R['full']}
        for j, a in enumerate(ARMS):
            o['arms'][a] = {m: dict(point=float(R[m][0, j]), refit_sd=float(np.nanstd(R[m][1:, j])),
                                    fixed_ci=np.quantile(R['fixed_' + m][1:, j], [.025, .975]).tolist()) for m in ('prm', 'auc')}
        ok = ~R['fail'][1:]
        for a, b in CONTRASTS:
            ia, ib = ARMS.index(a), ARMS.index(b); co = o['contrasts'][f'{a} - {b}'] = {}
            for m in ('prm', 'auc'):
                dr = R[m][:, ia] - R[m][:, ib]; df = R['fixed_' + m][:, ia] - R['fixed_' + m][:, ib]
                drr = dr[1:][ok] if a in T_ARMS or b in T_ARMS else dr[1:]
                rci = [float(np.quantile(drr, .025)), float(np.quantile(drr, .975))]
                fci = [float(np.quantile(df[1:], .025)), float(np.quantile(df[1:], .975))]
                co[m] = dict(point=float(dr[0]), refit_ci=rci, refit_mean=float(drr.mean()), refit_n=int(len(drr)),
                             fixed_ci=fci, sig_loss=bool(rci[1] < 0), sig_gain=bool(rci[0] > 0))
        st = o['stability']
        st['fail_draws'] = int(R['fail'][1:].sum())
        st['copy_flag_mismatch_total'] = int(R['copy_flag_mismatch'].sum())
        st['K_full'] = int(R['K'][0]); st['K_share_equal'] = float((R['K'][1:] == R['K'][0]).mean())
        st['K_counts'] = {int(k): int(v) for k, v in zip(*np.unique(R['K'][1:], return_counts=True))}
        st['ari_median'] = float(np.median(R['ari'][1:])); st['ari_share_1'] = float((R['ari'][1:] > 1 - 1e-12).mean())
        st['sign_agree'] = (R['sign'][1:][ok] == R['sign'][0]).mean(0).round(3).tolist()
        st['prev_T16_q'] = np.nanquantile(R['prev'][1:], [.025, .5, .975]).round(4).tolist()
        st['prev_C4U_q'] = np.quantile(R['prev_c4u'][1:], [.025, .5, .975]).round(4).tolist()
        st['majority_all_positive_share'] = float((R['n_pos'][1:][ok] == R['K'][1:][ok]).mean())
        st['agree_max_abs_share'] = float(R['agree_max_abs'][1:][ok].mean())
        st['neg_lw_share'] = float((R['neg_lw'][1:][ok] > 0).mean())
        st['collapse_share'] = float((R['prm'][1:, ARMS.index('C4U-T16')][ok] < R['prm'][0, ARMS.index('C4U-T16')] - 2).mean())
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000); ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--chunks', type=int, default=8); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        key, res = task(('prmbench|qwen_prm_7b|R1', [0, 1, 2]))
        for j, arm in enumerate(ARMS):
            print(f'{arm:18s} PRMScore {res["prm"][0, j]:.4f} within {res["auc"][0, j]:.4f} | draws {np.round(res["prm"][1:, j], 2)}')
        print(json.dumps({k: v for k, v in res['full'].items()}, default=float)[:1500])
        print(f'smoke OK (nothing written) {res["sec"]:.0f}s'); return
    keys = [f'prmbench|{p}|R1' for p in PRMS]
    rows = np.arange(a.B + 1); parts = np.array_split(rows, a.chunks)
    tasks = [(k, part.tolist()) for k in keys for part in parts]
    t0 = time.time(); got = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, res in ex.map(task, tasks):
            got.setdefault(key, []).append(res)
            print(f'{key} rows {res["rows"][0]}-{res["rows"][-1]} {res["sec"]:.0f}s', flush=True)
    cellres = {}
    cat = ('rows', 'auc', 'prm', 'K', 'ari', 'fail', 'prev', 'prev_c4u', 'sign', 'n_pos', 'agree_max_abs', 'neg_lw',
           'copy_flag_mismatch')
    for key, ps in got.items():
        ps.sort(key=lambda r: r['rows'][0])
        R = {k: np.concatenate([p[k] for p in ps]) for k in cat}
        assert np.array_equal(R['rows'], rows)
        R['fixed_auc'], R['fixed_prm'], R['full'] = ps[0]['fixed_auc'], ps[0]['fixed_prm'], ps[0]['full']
        assert np.allclose(R['prm'][0], R['fixed_prm'][0], equal_nan=True)
        cellres[key] = R
    S = summarize(cellres, a.B)
    for key, o in S.items():
        st = o['stability']
        print(key, 'K', st['K_full'], 'K same', st['K_share_equal'], 'ARI med', st['ari_median'], 'fail', st['fail_draws'],
              'copy mism', st['copy_flag_mismatch_total'], 'collapse', st['collapse_share'], flush=True)
        for j, arm in enumerate(ARMS):
            print(f"   {arm:18s} PRMScore {o['arms'][arm]['prm']['point']:.2f} within {o['arms'][arm]['auc']['point']:.4f}")
        for nm, co in o['contrasts'].items():
            m = co['prm']; u = co['auc']
            print(f"   {nm:30s} {m['point']:+.2f} fixed {np.round(m['fixed_ci'], 2)} refit {np.round(m['refit_ci'], 2)}"
                  f"{' LOSS' if m['sig_loss'] else ''}{' GAIN' if m['sig_gain'] else ''} | within {u['point']:+.4f}"
                  f" refit {np.round(u['refit_ci'], 4)}", flush=True)
    (HERE / 'cells').mkdir(exist_ok=True)
    for key, R in cellres.items():
        np.savez_compressed(HERE / 'cells' / (key.replace('|', '__') + '.npz'), arms=np.array(ARMS),
                            **{k: v for k, v in R.items() if k != 'full'})
    (HERE / 'RESULTS.json').write_text(json.dumps(dict(summary=S, arms=ARMS, contrasts=CONTRASTS, B=a.B,
                                                       sec=time.time() - t0), indent=1, default=float))
    print(f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
