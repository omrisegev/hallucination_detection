"""Refit bootstrap (Step 513): refit the WHOLE pipeline on every resampled cell. Design and the decision rule,
fixed before the run, are in README.md.

Arms: C4.EQ / C4.Us / C4.U / C10.EQ (= C10) / C10.Us / C10.U (lit_within/run.py:method, sharing one L-SML fit and
one vote matrix per draw), AUTO+GAP and TELE16+GAP (L-SML on [z(PRM), N16] / on N16, GAP flags).
Draws: rows 1..B of E.boot_weights(c) (the draws of every earlier fixed-fit CI). Row 0 = full sample.
Parity (asserted on row 0): C-arm rank and flags == lit_within method() bit for bit; PRMScore == lit_within
RESULTS.json; AUTO+GAP / TELE16+GAP PRMScore == papers_cmp out/RESULTS.json; fixed-fit CI over all 2000 draws ==
lit_within 'minus_C10' for C4.Us, C10.Us, C4.U.
python run.py [--B 1000] [--workers 12] -> cells/*.npz, RESULTS.json (summary), run.log
python run.py --cell socratic qwen_prm_7b R0 --B 3 --workers 1   (smoke; writes nothing)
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
_s = importlib.util.spec_from_file_location('lw_run', RR / 'review_after_stage4/lit_within/run.py')
L = importlib.util.module_from_spec(_s); sys.modules['lw_run'] = L; _s.loader.exec_module(L)
R10, C, W, E, S8, M, SC = L.R10, L.C, L.W, L.E, L.S8, L.M, L.SC
REF_LW = json.loads((RR / 'review_after_stage4/lit_within/RESULTS.json').read_text())
REF_PC = json.loads((RR / 'review_after_stage4/papers_cmp/out/RESULTS.json').read_text())

CARMS = [f'{b}.{w}' for b in ('C4', 'C10') for w in ('EQ', 'Us', 'U')]
ARMS = CARMS + ['AUTO+GAP', 'TELE16+GAP']
CELLS = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
CONTRASTS = [('C4.Us', 'C10.EQ'),                                                    # primary
             ('C4.Us', 'C4.EQ'), ('C4.U', 'C4.Us'), ('C10.Us', 'C10.EQ'), ('C4.EQ', 'C10.EQ'), ('C4.U', 'C10.EQ'),
             ('C10.EQ', 'AUTO+GAP'), ('C4.Us', 'AUTO+GAP'), ('C4.U', 'AUTO+GAP'),
             ('C10.EQ', 'TELE16+GAP'), ('C4.Us', 'TELE16+GAP'), ('C4.U', 'TELE16+GAP')]


def fit_arms(off, X, ab, Z16):
    """All arms on one (possibly resampled) cell. C-arms reproduce lit_within method() exactly: the flips and |u| do
    not depend on the weight mode, so they are computed once per orientation base."""
    cc = SimpleNamespace(off=off)
    s, g, _ = C.lsml(X, X[:, 0])
    V0 = C.votes(SimpleNamespace(c=cc), X, s, ab)
    c4_sign = np.array([1] + [1 if np.corrcoef(X[:, j], s)[0, 1] >= 0 else -1 for j in range(1, X.shape[1])], np.int8)
    Xo0 = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo0 = (Xo0 - Xo0.mean(0)) / Xo0.std(0)
    groups = np.unique(g[g >= 0])
    out = {}
    diag = dict(K=len(groups), g=g.astype(np.int16), c4_sign=c4_sign, c10_flip=np.zeros(X.shape[1], bool),
                prev=np.zeros(len(CARMS)), w_anchor=np.zeros(len(CARMS)))
    for base, flip in (('C4', False), ('C10', True)):
        Xo, V, U = Xo0.copy(), V0.copy(), {}
        for k in groups:
            idx = np.flatnonzero(g == k)
            if len(idx) >= 3:
                la = int(np.flatnonzero(idx == 0)[0]) if 0 in idx else None
                fl, U[k] = R10.group_flips(Xo[:, idx], la, s)
                if flip and fl.any():
                    for col in idx[fl]:
                        Xo[:, col] = -Xo[:, col]
                        V[:, col] = -V[:, col] if col in ab else np.where(S8.gap_flags(cc, Xo[:, col]), 1., -1.)
                    diag['c10_flip'][idx[fl]] = True
        for wm in ('EQ', 'Us', 'U'):
            VG, XG, ag = [], [], None
            for k in groups:
                idx = np.flatnonzero(g == k); wt = np.ones(len(idx))
                if len(idx) >= 3 and wm != 'EQ':
                    wt = np.abs(U[k])
                wt = wt / wt.sum()
                Vk, Xk = V[:, idx], Xo[:, idx]
                if 0 in idx:
                    ag = len(VG)
                vote = np.where((Vk @ wt if wm == 'U' else Vk.mean(1)) > 0, 1., -1.)
                xs = Xk @ wt if wm != 'EQ' else Xk.mean(1)
                VG.append(vote); XG.append((xs - xs.mean()) / xs.std())
            VG, XG = np.column_stack(VG), np.column_stack(XG)
            sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
            P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
            lw = W.lw(sp['psi'], sp['eta'])
            rank = XG @ lw
            nm = f'{base}.{wm}'; i = CARMS.index(nm)
            out[nm] = (rank, E.topk_flags(rank, off, np.rint(np.add.reduceat(P, off[:-1])).astype(int)))
            diag['prev'][i] = float(sp['prevalence']); diag['w_anchor'][i] = float(lw[ag])
    sa, _ = S8.auto(Z16, X[:, 0]); out['AUTO+GAP'] = (sa, S8.gap_flags(cc, sa))
    st, _ = S8.fit(Z16); out['TELE16+GAP'] = (st, S8.gap_flags(cc, st))
    return out, diag


def resample_index(off, w):
    """Rows of the materialized draw (each answer repeated w_a times, in answer order) and its offsets."""
    n = np.diff(off); rep = np.repeat(np.arange(len(n)), w); ln = n[rep]
    off_b = np.r_[0, np.cumsum(ln)]
    return np.repeat(off[:-1][rep], ln) + (np.arange(off_b[-1]) - np.repeat(off_b[:-1], ln)), off_b, rep


def step_counts(err, keep, F, off):
    """The step part of E.counts_by_answer: [tp, fp, tn, fn] per answer, POSITIVE = valid, kept steps only."""
    yv, pv = ~err, ~F
    cols = np.column_stack([yv & pv & keep, ~yv & pv & keep, ~yv & ~pv & keep, yv & ~pv & keep]).astype(np.int64)
    return np.add.reduceat(cols, off[:-1], axis=0)


def draw_stats(c, ans_eval, wk, idx, off_b, rep, Cempty, rank_b, F_b):
    """Within-AUC and PRMScore scored copy by copy on the materialized draw (= S8.boot's count weighting when the
    copies agree; well defined when float noise makes them differ). Cempty: per-answer counts of the empty steps
    (Socratic official scoring, method-independent)."""
    ev = ans_eval[rep]
    wa = E.per_answer_auc(c.err[idx], rank_b, off_b, None if wk is None else wk[idx]); wa[~ev] = np.nan
    Cm = (step_counts(c.err[idx], c.keep[idx], F_b, off_b) + Cempty[rep]) * ev[:, None]
    return float(np.nanmean(wa)), float((1. if c.bench == 'prmbench' else 100.) * E.official_from_counts(Cm.sum(0), c.bench))


def load(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep)
    Wb, inv, _ = E.boot_weights(c)
    return c, ans_eval, X, ab, wk, E.channels(c, 'N16'), Wb[:, inv]


def stat_rows(c, ans_eval, wk, rank, F):
    wa = E.per_answer_auc(c.err, rank, c.off, wk); wa[~ans_eval] = np.nan
    return wa, E.counts_by_answer(c, F) * ans_eval[:, None]


def weighted(c, st, w):
    """S8.boot's formula: count-weighted mean within-AUC and pooled official PRMScore (w: (n,) or (B, n))."""
    wa, Cm = st; f = np.isfinite(wa); scale = 1. if c.bench == 'prmbench' else 100.
    return (w @ np.where(f, wa, 0)) / (w @ f), scale * E.official_from_counts(w @ Cm, c.bench)


def task(args):
    """One cell, a chunk of draw rows. Row 0 also runs the parity checks and the fixed-fit statistics."""
    bench, prm, rep, rows = args
    t0 = time.time(); key = f'{bench}|{prm}|{rep}'
    c, ans_eval, X, ab, wk, Z16, Wa = load(bench, prm, rep)
    nA = len(ARMS); res = dict(rows=np.asarray(rows), auc=np.zeros((len(rows), nA)), prm=np.zeros((len(rows), nA)),
                               K=np.zeros(len(rows), int), ari=np.zeros(len(rows)), c4_sign=[], c10_flip=[], g=[],
                               prev=[], w_anchor=[], copy_flag_mismatch=np.zeros((len(rows), nA), int),
                               copy_rank_maxdiff=np.zeros((len(rows), nA)))
    assert (np.diff(c.off) > 0).all()
    F_none = np.zeros(c.off[-1], bool)
    Cempty = E.counts_by_answer(c, F_none) - step_counts(c.err.astype(bool), c.keep.astype(bool), F_none, c.off)
    assert c.bench != 'prmbench' or not Cempty.any()
    g_full = None
    for r_i, b in enumerate(rows):
        w = Wa[b].astype(int)
        if b == 0:
            idx, off_b, rep = np.arange(c.off[-1]), c.off, np.arange(len(c.off) - 1)
        else:
            idx, off_b, rep = resample_index(c.off, w)
        out, d = fit_arms(off_b, X[idx], {k: v[idx] for k, v in ab.items()}, Z16[idx])
        if g_full is None:
            g_full = fit_arms(c.off, X, ab, Z16)[1]['g'] if b != 0 else d['g']
        for j, a in enumerate(ARMS):
            rank_b, F_b = out[a]
            rank_f = np.zeros(c.off[-1]); F_f = np.zeros(c.off[-1], bool)
            rank_f[idx] = rank_b; F_f[idx] = F_b                          # last copy wins; diagnostic only
            res['copy_flag_mismatch'][r_i, j] = int((F_f[idx] != F_b).sum())
            res['copy_rank_maxdiff'][r_i, j] = float(np.abs(rank_f[idx] - rank_b).max())
            res['auc'][r_i, j], res['prm'][r_i, j] = draw_stats(c, ans_eval, wk, idx, off_b, rep, Cempty, rank_b, F_b)
            if b == 0:
                st0 = stat_rows(c, ans_eval, wk, rank_b, F_b)
                assert np.array_equal(st0[1], (step_counts(c.err.astype(bool), c.keep.astype(bool), F_b, c.off) + Cempty) * ans_eval[:, None])
                assert abs(res['prm'][r_i, j] - S8.point(c, st0)['gap_prmscore']) < 1e-12
                if a in CARMS:
                    ref = L.method(c, X, ab, a.startswith('C10'), a.split('.')[1])
                    assert np.array_equal(ref['rank'], rank_b) and np.array_equal(ref['F0'], F_b), f'parity method {key} {a}'
                    assert abs(res['prm'][r_i, j] - REF_LW[key][a]['gap_prmscore']) < 1e-9, f'parity PRMS {key} {a}'
                else:
                    pc = REF_PC[key]['methods'][a]['prmscore']
                    assert abs(res['prm'][r_i, j] - pc) < 1e-6, f'parity {key} {a}: {res["prm"][r_i, j]} vs {pc}'
        res['K'][r_i] = d['K']; res['ari'][r_i] = adjusted_rand_score(g_full, d['g'])
        for kk in ('c4_sign', 'c10_flip', 'g', 'prev', 'w_anchor'):
            res[kk].append(d[kk])
    for kk in ('c4_sign', 'c10_flip', 'g', 'prev', 'w_anchor'):
        res[kk] = np.array(res[kk])
    if 0 in rows:                                                          # fixed fit: full-data fit, all 2000 draws
        out0, _ = fit_arms(c.off, X, ab, Z16)
        sts = {a: stat_rows(c, ans_eval, wk, *out0[a]) for a in ARMS}
        fx = {a: weighted(c, sts[a], Wa) for a in ARMS}
        res['fixed_auc'] = np.column_stack([fx[a][0] for a in ARMS]); res['fixed_prm'] = np.column_stack([fx[a][1] for a in ARMS])
        for a in ('C4.Us', 'C10.Us', 'C4.U'):                             # CI parity vs S8.boot in lit_within
            d = res['fixed_prm'][:, ARMS.index(a)] - res['fixed_prm'][:, ARMS.index('C10.EQ')]
            ci = [np.quantile(d[1:], .025), np.quantile(d[1:], .975)]
            assert np.allclose(ci, REF_LW[key][a]['minus_C10']['official']['ci'], atol=1e-9), f'CI parity {key} {a}'
    res['sec'] = time.time() - t0
    return key, res


def summarize(cellres, B):
    S = {}
    for key, R in cellres.items():
        o = S[key] = {'B': int(B), 'arms': {}, 'contrasts': {}, 'stability': {}}
        for j, a in enumerate(ARMS):
            o['arms'][a] = {m: dict(point=float(R[m][0, j]), refit_sd=float(R[m][1:, j].std()),
                                    fixed_sd=float(R['fixed_' + m][1:B + 1, j].std())) for m in ('prm', 'auc')}
        for a, b in CONTRASTS:
            ia, ib = ARMS.index(a), ARMS.index(b); co = o['contrasts'][f'{a} - {b}'] = {}
            for m in ('prm', 'auc'):
                dr = R[m][:, ia] - R[m][:, ib]; df = R['fixed_' + m][:B + 1, ia] - R['fixed_' + m][:B + 1, ib]
                rci = [float(np.quantile(dr[1:], .025)), float(np.quantile(dr[1:], .975))]
                fci = [float(np.quantile(df[1:], .025)), float(np.quantile(df[1:], .975))]
                co[m] = dict(point=float(dr[0]), refit_ci=rci, refit_mean=float(dr[1:].mean()), fixed_ci=fci,
                             width_ratio=float((rci[1] - rci[0]) / max(fci[1] - fci[0], 1e-12)),
                             sig_loss=bool(rci[1] < 0), sig_gain=bool(rci[0] > 0))
        st = o['stability']
        st['copy_flag_mismatch_total'] = int(R['copy_flag_mismatch'].sum())
        st['copy_rank_maxdiff'] = float(R['copy_rank_maxdiff'].max())
        st['K_full'] = int(R['K'][0]); st['K_share_equal'] = float((R['K'][1:] == R['K'][0]).mean())
        st['ari_median'] = float(np.median(R['ari'][1:])); st['ari_share_1'] = float((R['ari'][1:] > 1 - 1e-12).mean())
        st['c4_sign_full'] = R['c4_sign'][0].tolist()
        st['c4_sign_agree'] = (R['c4_sign'][1:] == R['c4_sign'][0]).mean(0).round(3).tolist()
        st['c10_flip_full'] = np.flatnonzero(R['c10_flip'][0]).tolist()
        st['c10_flip_rate'] = R['c10_flip'][1:].mean(0).round(3).tolist()
        st['c10_flipset_same'] = float((R['c10_flip'][1:] == R['c10_flip'][0]).all(1).mean())
        st['prev_full'] = dict(zip(CARMS, R['prev'][0].round(4).tolist()))
        st['prev_q'] = {a: np.quantile(R['prev'][1:, i], [.025, .5, .975]).round(4).tolist() for i, a in enumerate(CARMS)}
        st['w_anchor_neg_share'] = {a: float((R['w_anchor'][1:, i] <= 0).mean()) for i, a in enumerate(CARMS)}
    return S


def decide(S):
    def nsig(contrast, bench, kind):
        return sum(S[k]['contrasts'][contrast]['prm'][kind] for k in S if k.startswith(bench))
    p_loss = {b: nsig('C4.Us - C10.EQ', b, 'sig_loss') for b in ('prmbench', 'socratic')}
    rule1 = p_loss['prmbench'] <= 1 and p_loss['socratic'] <= 1
    u_loss = nsig('C4.U - C4.Us', 'prmbench', 'sig_loss') + nsig('C4.U - C4.Us', 'socratic', 'sig_loss')
    adopted = ('C4.U' if u_loss == 0 else 'C4.Us') if rule1 else None
    hist = None
    if adopted:
        hist = {ref: {k: S[k]['contrasts'][f'{adopted} - {ref}']['prm'] for k in S} for ref in ('AUTO+GAP', 'TELE16+GAP')}
    return dict(C4Us_minus_C10_sig_losses=p_loss, rule1_adopt_C4Us=bool(rule1), C4U_minus_C4Us_sig_losses=int(u_loss),
                adopted=adopted, historical=hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--chunks', type=int, default=4); ap.add_argument('--cell', nargs=3)
    a = ap.parse_args()
    cells = [tuple(a.cell)] if a.cell else CELLS
    rows = np.arange(a.B + 1); parts = np.array_split(rows, a.chunks if a.B >= a.chunks else 1)
    tasks = [(b, p, r, part.tolist()) for b, p, r in cells for part in parts]
    t0 = time.time(); got = {}
    if a.workers == 1:
        results = map(task, tasks)
    else:
        ex = ProcessPoolExecutor(a.workers); results = ex.map(task, tasks)
    for key, res in results:
        got.setdefault(key, []).append(res)
        print(f'{key} rows {res["rows"][0]}-{res["rows"][-1]} {res["sec"]:.0f}s', flush=True)
    cellres = {}
    for key, parts_ in got.items():
        parts_.sort(key=lambda r: r['rows'][0])
        R = {k: np.concatenate([p[k] for p in parts_]) for k in ('rows', 'auc', 'prm', 'K', 'ari', 'c4_sign', 'c10_flip', 'g', 'prev', 'w_anchor',
                                                            'copy_flag_mismatch', 'copy_rank_maxdiff')}
        assert np.array_equal(R['rows'], rows)
        R['fixed_auc'], R['fixed_prm'] = parts_[0]['fixed_auc'], parts_[0]['fixed_prm']
        assert np.allclose(R['prm'][0], R['fixed_prm'][0]) and np.allclose(R['auc'][0], R['fixed_auc'][0])
        cellres[key] = R
    S = summarize(cellres, a.B)
    for key, o in S.items():
        print(key, 'copy mism', o['stability']['copy_flag_mismatch_total'], 'rank diff', o['stability']['copy_rank_maxdiff'], 'K', o['stability']['K_full'], 'K same', o['stability']['K_share_equal'], 'ARI med', o['stability']['ari_median'],
              'C10 flips', o['stability']['c10_flip_full'], 'flip-set same', o['stability']['c10_flipset_same'], flush=True)
        for nm, co in o['contrasts'].items():
            m = co['prm']
            print(f"   {nm:22s} {m['point']:+.2f} fixed {np.round(m['fixed_ci'], 2)} refit {np.round(m['refit_ci'], 2)}"
                  f" x{m['width_ratio']:.1f}{' LOSS' if m['sig_loss'] else ''}{' GAIN' if m['sig_gain'] else ''}", flush=True)
    if a.cell:
        print('smoke OK (nothing written)', f'{time.time() - t0:.0f}s'); return
    D = decide(S)
    print('DECISION', json.dumps(D['C4Us_minus_C10_sig_losses']), 'rule1', D['rule1_adopt_C4Us'],
          'C4.U-C4.Us losses', D['C4U_minus_C4Us_sig_losses'], 'adopted', D['adopted'], flush=True)
    (HERE / 'cells').mkdir(exist_ok=True)
    for key, R in cellres.items():
        np.savez_compressed(HERE / 'cells' / (key.replace('|', '__') + '.npz'), arms=np.array(ARMS), carms=np.array(CARMS), **R)
    (HERE / 'RESULTS.json').write_text(json.dumps(dict(summary=S, decision=D, arms=ARMS, contrasts=CONTRASTS,
                                                       sec=time.time() - t0), indent=1, default=float))
    print(f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
