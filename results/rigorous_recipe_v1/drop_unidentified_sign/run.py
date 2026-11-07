"""C4.U-D: frozen C4.U with members whose C4 sign is not identified removed (Step 515). Protocol and decision rule,
fixed before the run: README.md.

Reuses the Step-513 refit machinery (refit_bootstrap/run.py): same draws, same in-sample scoring.
python run.py [--B 1000] [--workers 14]         -> cells/*.npz, RESULTS.json, run.log
python run.py --cell socratic qwen_prm_7b R0 --B 3 --workers 1   (smoke; prints parity and drop counts, writes nothing)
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

HERE = Path(__file__).resolve().parent
RR = HERE.parent
sys.path.insert(0, str(RR))


def _mod(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m)
    return m


RB = _mod('rb_run', RR / 'refit_bootstrap/run.py')
FZ = _mod('frozen_c4u_mod', RR / 'frozen_c4u/c4u.py')
C, E, M, SC, W = FZ.C, FZ.E, FZ.M, FZ.SC, FZ.W
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402

B_IN, SEED_IN = 500, 0
ARMS = ['C4.U', 'C4.U-D']
HIST = ['AUTO+GAP', 'TELE16+GAP']


def sign_unidentified(X, s, off, cols):
    """For each column in `cols`: True if the 95% percentile interval of corr(x_j, s) over B_IN answer-level bootstrap
    resamples contains 0 (s fixed). Exact weighted Pearson from per-answer sums."""
    A = len(off) - 1
    n = np.diff(off).astype(float)
    xs = X[:, cols]
    Sx = np.add.reduceat(xs, off[:-1], axis=0); Sxx = np.add.reduceat(xs * xs, off[:-1], axis=0)
    Sxs = np.add.reduceat(xs * s[:, None], off[:-1], axis=0)
    Ss = np.add.reduceat(s, off[:-1]); Sss = np.add.reduceat(s * s, off[:-1])
    Wi = np.random.default_rng(SEED_IN).multinomial(A, np.full(A, 1. / A), size=B_IN).astype(float)
    N, Ts, Tss = Wi @ n, Wi @ Ss, Wi @ Sss
    Tx, Txx, Txs = Wi @ Sx, Wi @ Sxx, Wi @ Sxs
    cov = N[:, None] * Txs - Tx * Ts[:, None]
    var = (N[:, None] * Txx - Tx ** 2) * (N * Tss - Ts ** 2)[:, None]
    r = cov / np.sqrt(np.maximum(var, 1e-300))
    lo, hi = np.quantile(r, .025, axis=0), np.quantile(r, .975, axis=0)
    return (lo <= 0) & (hi >= 0)


def fit_two(off, X, ab):
    """C4.U and C4.U-D on one (possibly resampled) cell, sharing s, the partition and the votes. The C4.U branch is
    the arithmetic of frozen_c4u/c4u.py (asserted bitwise on row 0)."""
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=SimpleNamespace(off=off)), X, s, ab)
    sign = np.array([1.] + [1. if np.corrcoef(X[:, j], s)[0, 1] >= 0 else -1. for j in range(1, X.shape[1])])
    Xo = np.column_stack([X[:, j] if sign[j] > 0 else -X[:, j] for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    tested = np.flatnonzero((g >= 0) & (np.arange(X.shape[1]) >= 1))
    drop = np.zeros(X.shape[1], bool)
    drop[tested] = sign_unidentified(X, s, off, tested)
    out, info = {}, dict(drop=drop, g=g.astype(np.int16), sign=sign.astype(np.int8))
    for arm in ARMS:
        keep = ~drop if arm == 'C4.U-D' else np.ones(X.shape[1], bool)
        ag = None; VG, XG = [], []
        for k in np.unique(g[g >= 0]):
            idx = np.flatnonzero((g == k) & keep)
            if len(idx) == 0:
                continue
            wt = np.ones(len(idx))
            if len(idx) >= 3:
                wt = np.abs(rank_one_offdiag(np.cov(Xo[:, idx].T)))
            wt = wt / wt.sum()
            if 0 in idx:
                ag = len(VG)
            VG.append(np.where(V[:, idx] @ wt > 0, 1., -1.))
            xs = Xo[:, idx] @ wt
            XG.append((xs - xs.mean()) / xs.std())
        if len(VG) < 3 or ag is None:
            out[arm] = None; info[f'K_{arm}'] = len(VG); continue
        VG, XG = np.column_stack(VG), np.column_stack(XG)
        sp = M.spectral_binary(VG, anchor=ag)
        P = SC.posterior(VG, sp['psi'], sp['eta'], float(np.clip(sp['prevalence'], .01, .99)))
        rank = XG @ W.lw(sp['psi'], sp['eta'])
        k_ = np.rint(np.add.reduceat(P, off[:-1])).astype(int)
        out[arm] = (rank, E.topk_flags(rank, off, k_))
        info[f'K_{arm}'] = VG.shape[1]; info[f'prev_{arm}'] = float(sp['prevalence'])
    assert out['C4.U'] is not None, 'C4.U failed (never happened in Step 513)'
    info['fail'] = out['C4.U-D'] is None
    if info['fail']:
        out['C4.U-D'] = out['C4.U']                                    # declared in README: scored as C4.U, counted
    return out, info


def task(args):
    bench, prm, rep, rows = args
    t0 = time.time(); key = f'{bench}|{prm}|{rep}'
    c, ans_eval, X, ab, wk, _, Wa = RB.load(bench, prm, rep)
    ref = np.load(RR / 'refit_bootstrap/cells' / (key.replace('|', '__') + '.npz'))
    rarms = list(ref['arms']); iu = rarms.index('C4.U')
    F_none = np.zeros(c.off[-1], bool)
    Cempty = E.counts_by_answer(c, F_none) - RB.step_counts(c.err.astype(bool), c.keep.astype(bool), F_none, c.off)
    res = dict(rows=np.asarray(rows), auc=np.zeros((len(rows), 2)), prm=np.zeros((len(rows), 2)), drop=[], g=[],
               fail=np.zeros(len(rows), bool), K=np.zeros((len(rows), 2), int), prev=np.zeros((len(rows), 2)))
    for r_i, b in enumerate(rows):
        if b == 0:
            idx, off_b, rp = np.arange(c.off[-1]), c.off, np.arange(len(c.off) - 1)
        else:
            idx, off_b, rp = RB.resample_index(c.off, Wa[b].astype(int))
        out, d = fit_two(off_b, X[idx], {k: v[idx] for k, v in ab.items()})
        for j, a in enumerate(ARMS):
            res['auc'][r_i, j], res['prm'][r_i, j] = RB.draw_stats(c, ans_eval, wk, idx, off_b, rp, Cempty, *out[a])
            res['K'][r_i, j] = d[f'K_{a}']; res['prev'][r_i, j] = d.get(f'prev_{a}', np.nan)
        res['drop'].append(d['drop']); res['g'].append(d['g']); res['fail'][r_i] = d['fail']
        assert abs(res['prm'][r_i, 0] - ref['prm'][b, iu]) < 1e-9 and abs(res['auc'][r_i, 0] - ref['auc'][b, iu]) < 1e-9, \
            f'parity vs Step 513 {key} row {b}: {res["prm"][r_i, 0]} vs {ref["prm"][b, iu]}'
        if b == 0:
            sign0 = d['sign']
            fz = FZ.c4u(c, X, ab)
            assert np.array_equal(fz['rank'], out['C4.U'][0]) and np.array_equal(fz['flags'], out['C4.U'][1]), f'parity frozen {key}'
    res['drop'] = np.array(res['drop']); res['g'] = np.array(res['g'])
    res['hist_prm'] = ref['prm'][rows][:, [rarms.index(h) for h in HIST]]
    res['hist_auc'] = ref['auc'][rows][:, [rarms.index(h) for h in HIST]]
    lab = {}
    if 0 in rows:                                                      # labelled diagnostic, full data only
        r0 = list(rows).index(0)
        for j in np.flatnonzero(res['drop'][r0]):
            wa = E.per_answer_auc(c.err, sign0[j] * X[:, j], c.off, wk); wa[~ans_eval] = np.nan
            lab[int(j)] = float(np.nanmean(wa))
    res['label_within_auc_dropped'] = json.dumps(lab)
    res['sec'] = time.time() - t0
    return key, res


def ci(x):
    return [float(np.quantile(x, .025)), float(np.quantile(x, .975))]


def summarize(cellres, names):
    S = {}
    for key, R in cellres.items():
        o = S[key] = {}
        p, a, hp, ha = R['prm'], R['auc'], R['hist_prm'], R['hist_auc']
        o['prmscore'] = {ARMS[j]: float(p[0, j]) for j in range(2)}
        o['within_auc'] = {ARMS[j]: float(a[0, j]) for j in range(2)}
        con = o['contrasts'] = {}
        pairs = [('C4.U-D - C4.U', p[:, 1] - p[:, 0], a[:, 1] - a[:, 0])]
        for h, nm in enumerate(HIST):
            pairs += [(f'C4.U-D - {nm}', p[:, 1] - hp[:, h], a[:, 1] - ha[:, h]),
                      (f'C4.U - {nm}', p[:, 0] - hp[:, h], a[:, 0] - ha[:, h])]
        for nm, dp, da in pairs:
            con[nm] = dict(prm=dict(point=float(dp[0]), refit_ci=ci(dp[1:]), share_better=float((dp[1:] > 1e-9).mean()),
                                    share_worse=float((dp[1:] < -1e-9).mean()), sig_loss=bool(ci(dp[1:])[1] < 0),
                                    sig_gain=bool(ci(dp[1:])[0] > 0)),
                           auc=dict(point=float(da[0]), refit_ci=ci(da[1:])))
        thr = p[0, 0] - 2
        o['collapse_share'] = {ARMS[j]: float((p[1:, j] < thr).mean()) for j in range(2)}
        o['prm_q025'] = {ARMS[j]: float(np.quantile(p[1:, j], .025)) for j in range(2)}
        o['fail_share'] = float(R['fail'][1:].mean()); o['fail_full'] = bool(R['fail'][0])
        o['dropped_full'] = [names[j] for j in np.flatnonzero(R['drop'][0])]
        o['drop_rate'] = {names[j]: round(float(R['drop'][1:, j].mean()), 3) for j in range(len(names)) if R['drop'][1:, j].any()}
        o['K_full'] = R['K'][0].tolist()
        o['identical_share'] = float((np.abs(p[1:, 1] - p[1:, 0]) < 1e-12).mean())
        o['label_within_auc_dropped'] = {names[int(k)]: v for k, v in json.loads(str(R['label_within_auc_dropped'])).items()}
    return S


def decide(S):
    losses = [k for k in S if S[k]['contrasts']['C4.U-D - C4.U']['prm']['sig_loss']]
    sq = S['socratic|qwen_prm_7b|R0']['collapse_share']
    fails = [k for k in S if S[k]['fail_share'] > .01]
    r1, r2, r3 = not losses, sq['C4.U-D'] < sq['C4.U'], not fails
    return dict(sig_loss_cells=losses, rule1=r1, collapse_socratic_qwen7b=sq, rule2=r2, fail_cells=fails, rule3=r3,
                verdict='C4.U-D goes to Omri as a successor recipe' if (r1 and r2 and r3) else 'C4.U stays; negative result')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000); ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--chunks', type=int, default=4); ap.add_argument('--cell', nargs=3)
    a = ap.parse_args()
    cells = [tuple(a.cell)] if a.cell else RB.CELLS
    rows = np.arange(a.B + 1); parts = np.array_split(rows, a.chunks if a.B >= a.chunks else 1)
    tasks = [(b, p, r, part.tolist()) for b, p, r in cells for part in parts]
    t0 = time.time(); got = {}
    results = map(task, tasks) if a.workers == 1 else ProcessPoolExecutor(a.workers).map(task, tasks)
    for key, res in results:
        got.setdefault(key, []).append(res)
        print(f'{key} rows {res["rows"][0]}-{res["rows"][-1]} {res["sec"]:.0f}s', flush=True)
    names = column_names()
    cellres = {}
    for key, ps in got.items():
        ps.sort(key=lambda r: r['rows'][0])
        R = {k: np.concatenate([q[k] for q in ps]) for k in ('rows', 'auc', 'prm', 'drop', 'g', 'fail', 'K', 'prev', 'hist_prm', 'hist_auc')}
        R['label_within_auc_dropped'] = next(q['label_within_auc_dropped'] for q in ps if 0 in q['rows'])
        assert np.array_equal(R['rows'], rows)
        cellres[key] = R
    S = summarize(cellres, names)
    for key, o in S.items():
        c = o['contrasts']['C4.U-D - C4.U']['prm']
        print(key, 'dropped', o['dropped_full'], 'K', o['K_full'], 'D-U', f"{c['point']:+.2f}", np.round(c['refit_ci'], 2),
              'collapse', o['collapse_share'], 'fail', o['fail_share'], flush=True)
    if a.cell:
        print('smoke OK (nothing written)', f'{time.time() - t0:.0f}s'); return
    D = decide(S)
    print('DECISION', json.dumps(D), flush=True)
    (HERE / 'cells').mkdir(exist_ok=True)
    for key, R in cellres.items():
        np.savez_compressed(HERE / 'cells' / (key.replace('|', '__') + '.npz'), arms=np.array(ARMS), hist=np.array(HIST),
                            names=np.array(names), **R)
    (HERE / 'RESULTS.json').write_text(json.dumps(dict(summary=S, decision=D, B_in=B_IN, seed_in=SEED_IN,
                                                       sec=time.time() - t0), indent=1, default=float))
    print(f'{time.time() - t0:.0f}s')


def column_names():
    """zp, raw PRM p, then the 16 channel names (same order in both benchmarks; read from the PRMBench bundle)."""
    B = np.load(C.BUNDLE / 'INPUTS_qwen_prm_7b.npz')
    return ['zp', 'prm_p'] + [str(x)[4:] for x in B['names34'][18:34]]


if __name__ == '__main__':
    main()
