"""Sign-filter diagnostic (Omri, 2026-11-08). Labelled DIAGNOSTIC on development data; no candidate, no freeze change.

Questions:
  Q1. Per channel x PRM: is a weak channel weak because the recipe's label-free sign (C4: sign corr(x_j, s)) points the
      wrong way, or because it has little signal? And how much of each is step position?
  Q2. Can a label-free condition flag the wrongly-signed members (PRM vs majority disagreement, unidentified sign,
      C10 flip, C9 non-rank-one entry, position-driven sign, small |corr|), and does dropping what it flags help C4.U?
      Labelled oracles (drop / flip the truly wrong-signed members) give the headroom of any such filter.

Truth (labels, evaluation only): a member is WRONG-SIGNED if its within-AUC under the C4 sign is < .5.
Everything else uses the frozen C4.U arithmetic (frozen_c4u/c4u.py); parity with c4u() is asserted on every cell.

python run.py            -> RESULTS.json, MEMBERS.csv, ARMS.csv, run.log (stdout)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import csv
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
DU = _mod('du_run', RR / 'drop_unidentified_sign/run.py')
C, E, M, SC, W, S8 = FZ.C, FZ.E, FZ.M, FZ.SC, FZ.W, FZ.C.S8
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402

CELLS = [(b, p, 'R1' if b == 'prmbench' else 'R0') for b in ('prmbench', 'socratic')
         for p in ('qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm')]
B_REFIT, SEED_REFIT = 50, 1
TELE = list(range(2, 18))


def rel_pos(off):
    n = np.diff(off); i = np.arange(off[-1]) - np.repeat(off[:-1], n); nn = np.repeat(n, n)
    return np.where(nn > 1, i / np.maximum(nn - 1, 1), 0.)


def residualize(Y, r):
    """OLS residual of each column of Y on [1, r, r^2, r^3] (cubic in relative position, as position_probe)."""
    D = np.column_stack([np.ones_like(r), r, r ** 2, r ** 3])
    beta, *_ = np.linalg.lstsq(D, Y, rcond=None)
    return Y - D @ beta


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def fit_variant(c, off, X, ab, s, g, drop=None, flip=None):
    """C4.U with a fixed L-SML (s, g): optionally drop members (leave group score and vote) or flip their C4 sign
    (vote recomputed by GAP on the flipped orientation). drop=None, flip=None is c4u() exactly."""
    d = X.shape[1]
    drop = np.zeros(d, bool) if drop is None else drop
    flip = np.zeros(d, bool) if flip is None else flip
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    sign = np.array([1.] + [1. if corr(X[:, j], s) >= 0 else -1. for j in range(1, d)])
    for j in np.flatnonzero(flip):
        sign[j] = -sign[j]
        if j not in ab:
            V[:, j] = np.where(S8.gap_flags(c, sign[j] * X[:, j]), 1., -1.)
    Xo = np.column_stack([X[:, j] * sign[j] for j in range(d)])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    ag = None; VG, XG = [], []
    for k in np.unique(g[g >= 0]):
        idx = np.flatnonzero((g == k) & ~drop)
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
        return None
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag)
    P = SC.posterior(VG, sp['psi'], sp['eta'], float(np.clip(sp['prevalence'], .01, .99)))
    rank = XG @ W.lw(sp['psi'], sp['eta'])
    k = np.rint(np.add.reduceat(P, off[:-1])).astype(int)
    return rank, E.topk_flags(rank, off, k), float(sp['prevalence'])


def label_free_conditions(c, X, s, g):
    """Per column j (1..17): every label-free flag. Uses no labels."""
    d = X.shape[1]; off = c.off
    b = np.array([1.] + [1. if corr(X[:, j], s) >= 0 else -1. for j in range(1, d)])        # C4 sign
    a = np.array([1.] + [1. if corr(X[:, j], X[:, 0]) >= 0 else -1. for j in range(1, d)])  # PRM-anchor sign
    # majority of oriented telemetry peers: sign of sum_k sign(corr(x_j, b_k x_k)), k in TELE \ {j}
    R = np.corrcoef(X.T)
    m = np.ones(d)
    for j in range(1, d):
        peers = [k for k in TELE if k != j]
        m[j] = 1. if np.sum(np.sign(R[j, peers] * b[peers])) >= 0 else -1.
    # position-driven sign: C4 sign after removing a cubic in relative position from both x_j and s
    r = rel_pos(off)
    Rz = residualize(np.column_stack([X, s]), r)
    bp = np.array([1.] + [1. if corr(Rz[:, j], Rz[:, -1]) >= 0 else -1. for j in range(1, d)])
    cs = np.array([0.] + [corr(X[:, j], s) for j in range(1, d)])
    cpos = np.array([corr(X[:, j], r) for j in range(d)])
    # Step-515 v1: answer-bootstrap CI of corr(x_j, s) contains 0, s fixed
    unid = np.zeros(d, bool); unid[1:] = DU.sign_unidentified(X, s, off, list(range(1, d)))
    # Step-515 v2: sign agreement < 95% over B_REFIT answer resamples with L-SML refit
    A = len(off) - 1; rng = np.random.default_rng(SEED_REFIT); agree = np.zeros(d)
    for _ in range(B_REFIT):
        w = rng.multinomial(A, np.full(A, 1. / A))
        idx, off_b, _ = RB.resample_index(off, w)
        sb, _, _ = C.lsml(X[idx], X[idx, 0])
        for j in range(1, d):
            agree[j] += (1. if corr(X[idx, j], sb) >= 0 else -1.) == b[j]
    unid_refit = np.zeros(d, bool); unid_refit[1:] = agree[1:] / B_REFIT < .95
    # C10 flip and C9 non-rank-one entry, inside groups of >= 3 (sign of u: PRM anchor if present, else fewest flips)
    Xo = np.column_stack([X[:, j] * b[j] for j in range(d)]); Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    V = C.votes(SimpleNamespace(c=c), X, s, {})
    c10 = np.zeros(d, bool); c9 = np.zeros(d, bool)
    for k in np.unique(g[g >= 0]):
        idx = np.flatnonzero(g == k)
        if len(idx) < 3:
            continue
        u = rank_one_offdiag(np.cov(Xo[:, idx].T))
        u = u if (u[list(idx).index(0)] > 0 if 0 in idx else (u > 0).sum() >= (u < 0).sum()) else -u
        c10[idx] = u < 0
        uv = rank_one_offdiag(np.cov(V[:, idx].T))
        uv = uv if (uv[list(idx).index(0)] > 0 if 0 in idx else (uv > 0).sum() >= (uv < 0).sum()) else -uv
        c9[idx] = uv <= 0
    return dict(sign_c4=b, sign_prm=a, sign_major=m, sign_posneutral=bp, corr_s=cs, corr_pos=cpos,
                F_prm_vs_major=(a != m), F_prm_vs_c4=(a != b), F_unid_fixed=unid, F_unid_refit=unid_refit,
                agree_refit=agree / B_REFIT, F_c10_flip=c10, F_c9_entry=c9, F_pos_driven=(bp != b),
                F_small_corr=(np.abs(cs) < .05), group=g)


def task(cell):
    bench, prm, rep = cell; t0 = time.time(); key = f'{bench}|{prm}|{rep}'
    c, ans_eval, X, ab, wk, _, _ = RB.load(bench, prm, rep)
    off = c.off; d = X.shape[1]
    s, g, _ = C.lsml(X, X[:, 0])
    full = np.arange(off[-1]); rp = np.arange(len(off) - 1)
    Cempty = E.counts_by_answer(c, np.zeros(off[-1], bool)) - RB.step_counts(c.err.astype(bool), c.keep.astype(bool),
                                                                            np.zeros(off[-1], bool), off)

    def score(out):
        if out is None:
            return dict(fail=True)
        auc, ps = RB.draw_stats(c, ans_eval, wk, full, off, rp, Cempty, out[0], out[1])
        return dict(fail=False, PRMScore=ps, within_auc=auc, prevalence=out[2])

    base = fit_variant(c, off, X, ab, s, g)
    fz = FZ.c4u(c, X, ab)
    assert np.array_equal(fz['rank'], base[0]) and np.array_equal(fz['flags'], base[1]), f'parity c4u {key}'
    L = label_free_conditions(c, X, s, g)
    assert np.array_equal(L['sign_c4'], fz['c4_sign'])

    # ---- labels: evaluation only
    def wauc(x):
        wa = E.per_answer_auc(c.err, x, off, wk); wa[~ans_eval] = np.nan
        return float(np.nanmean(wa))
    Rz = residualize(X, rel_pos(off))
    auc_c4 = np.array([np.nan] + [wauc(L['sign_c4'][j] * X[:, j]) for j in range(1, d)])
    auc_pos_c4 = np.array([np.nan] + [wauc(L['sign_c4'][j] * Rz[:, j]) for j in range(1, d)])
    auc_position = wauc(rel_pos(off))
    wrong = np.zeros(d, bool); wrong[1:] = auc_c4[1:] < .5
    tele = np.zeros(d, bool); tele[TELE] = True

    arms = {'C4.U': score(base)}
    arms['ORACLE_drop_wrong'] = score(fit_variant(c, off, X, ab, s, g, drop=wrong & tele))
    arms['ORACLE_flip_wrong'] = score(fit_variant(c, off, X, ab, s, g, flip=wrong & tele))
    fl = [k for k in L if k.startswith('F_')]
    combos = {f: L[f] for f in fl}
    combos['F_prm_vs_major|F_pos_driven'] = L['F_prm_vs_major'] | L['F_pos_driven']
    combos['F_prm_vs_major&F_pos_driven'] = L['F_prm_vs_major'] & L['F_pos_driven']
    combos['F_c10_flip|F_pos_driven'] = L['F_c10_flip'] | L['F_pos_driven']
    for f, mask in combos.items():
        mk = mask & tele
        arms[f'DROP_{f}'] = score(fit_variant(c, off, X, ab, s, g, drop=mk)) if mk.any() else dict(same_as_C4U=True)
        arms[f'DROP_{f}']['n_dropped'] = int(mk.sum())
        arms[f'DROP_{f}']['dropped_wrong'] = int((mk & wrong).sum())
    members = []
    names = DU.column_names()
    for j in range(1, d):
        row = dict(cell=key, j=j, name=names[j], group=int(g[j]), auc_c4=auc_c4[j], auc_free=max(auc_c4[j], 1 - auc_c4[j]),
                   auc_pos_c4=auc_pos_c4[j], wrong=bool(wrong[j]), corr_s=L['corr_s'][j], corr_pos=L['corr_pos'][j],
                   agree_refit=L['agree_refit'][j])
        for f in combos:
            row[f] = bool(combos[f][j])
        members.append(row)
    return key, dict(arms=arms, members=members, auc_position=auc_position, sec=time.time() - t0)


def main():
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        res = dict(ex.map(task, CELLS))
    mem = [r for k in res for r in res[k]['members']]
    with open(HERE / 'MEMBERS.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(mem[0])); w.writeheader(); w.writerows(mem)
    rows = []
    for k in res:
        for a, v in res[k]['arms'].items():
            rows.append(dict(cell=k, arm=a, **{q: v.get(q) for q in ('PRMScore', 'within_auc', 'prevalence', 'fail',
                                                                    'n_dropped', 'dropped_wrong', 'same_as_C4U')}))
    with open(HERE / 'ARMS.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # detector quality of each label-free flag against WRONG (telemetry members only)
    tm = [r for r in mem if r['j'] >= 2]
    det = {}
    for f in [q for q in tm[0] if q.startswith('F_')]:
        tp = sum(r[f] and r['wrong'] for r in tm); fp = sum(r[f] and not r['wrong'] for r in tm)
        fn = sum((not r[f]) and r['wrong'] for r in tm)
        flagged_auc = [r['auc_c4'] for r in tm if r[f]]
        det[f] = dict(flagged=tp + fp, tp=tp, fp=fp, fn=fn,
                      fp_informative=sum(r[f] and r['auc_c4'] >= .55 for r in tm),
                      median_auc_flagged=float(np.median(flagged_auc)) if flagged_auc else None)
    out = dict(cells={k: dict(arms=v['arms'], auc_position=v['auc_position'], sec=v['sec']) for k, v in res.items()},
               detector=det, n_tele_members=len(tm), n_wrong=sum(r['wrong'] for r in tm),
               B_refit=B_REFIT, total_sec=time.time() - t0)
    json.dump(out, open(HERE / 'RESULTS.json', 'w'), indent=1, default=float)
    print(json.dumps(det, indent=1, default=float))
    for k in res:
        a = res[k]['arms']; b = a['C4.U']['PRMScore']
        print(k, f"C4.U {b:.2f}", ' '.join(f"{n}:{(v['PRMScore'] - b):+.2f}" for n, v in a.items()
                                            if n != 'C4.U' and v.get('PRMScore') is not None))
    print('total', time.time() - t0)


if __name__ == '__main__':
    main()
