"""Shared loader for study C (self-supervised thresholds, continuous count). Read-only use of existing code.

Imports C12's run.py (which itself loads C10 and the within_group_sml loader) and exposes:
  load_cell(bench, prm)  -> dict with c, X, Xo, V (C10 GAP votes after C10 orientation), g, s, f10 (C10 fit), etc.
  evaluate(...)          -> within-AUC, PRMScore, count diagnostics (labels used only here).
Labels (c.err) are touched only in functions named label_* / evaluate.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
HERE = Path(__file__).resolve().parent
RR = HERE.parents[1]
sys.path.insert(0, str(RR)); sys.path.insert(0, str(RR / 'global_votes_c12'))
_spec = importlib.util.spec_from_file_location('rr_c12_run', RR / 'global_votes_c12/run.py')
G12 = importlib.util.module_from_spec(_spec); sys.modules['rr_c12_run'] = G12; _spec.loader.exec_module(G12)
C, R10, W = G12.C, G12.R10, G12.W
E, S8, M, SC, K = C.E, C.S8, C.M, C.SC, C.K
CELLS = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]


def load_cell(bench, prm, rep=None):
    rep = rep or ('R1' if bench == 'prmbench' else 'R0')
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep)
    s, g, Xo, V = G12.c10_state(c, X, ab)
    f10 = G12.fit_from_votes(c, Xo, g, V)
    ref = R10.method_c10(c, X, ab, flip=True)
    k10 = np.add.reduceat(f10['P'], c.off[:-1])
    F10 = E.topk_flags(f10['rank'], c.off, np.rint(k10).astype(int))
    assert np.array_equal(f10['rank'], ref['rank']) and np.array_equal(F10, ref['F0']), 'C10 parity'
    keep = c.keep.astype(bool)
    pos = np.concatenate([np.arange(n) for n in np.diff(c.off)]).astype(float)
    nlen = np.repeat(np.diff(c.off), np.diff(c.off)).astype(float)
    return dict(bench=bench, prm=prm, rep=rep, c=c, ans_eval=ans_eval, X=X, ab=ab, wk=wk, s=s, g=g, Xo=Xo, V=V,
                f10=f10, F10=F10, keep=keep, off=c.off, pos=pos, nlen=nlen,
                relpos=np.where(nlen > 1, pos / np.maximum(nlen - 1, 1), 0.))


def group_matrix(d):
    """C10's group-level continuous scores XG (standardized group means of oriented members) and group votes VG."""
    g, Xo, V = d['g'], d['Xo'], d['V']
    XG, VG = [], []
    for k in np.unique(g[g >= 0]):
        idx = np.flatnonzero(g == k)
        xs = Xo[:, idx].mean(1); XG.append((xs - xs.mean()) / xs.std())
        VG.append(np.where(V[:, idx].mean(1) > 0, 1., -1.))
    return np.column_stack(XG), np.column_stack(VG)


def evaluate(d, score, k=None, F=None, P=None):
    """Labelled evaluation. score: ranking (higher = error). k: per-answer count (rounded inside) -> top-k flags.
    P: optional per-step posterior (for posterior within-AUC and prevalence)."""
    c, off, ans_eval, keep = d['c'], d['off'], d['ans_eval'], d['keep']
    err = c.err.astype(bool)
    if F is None:
        F = E.topk_flags(score, off, np.clip(np.rint(k), 0, None).astype(int))
    wa = E.per_answer_auc(c.err, score, off, d['wk']); wa[~ans_eval] = np.nan
    st = (wa, E.counts_by_answer(c, F) * ans_eval[:, None])
    out = dict(**S8.point(c, st))
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval
    kf = np.add.reduceat((F & keep).astype(int), off[:-1])
    out.update(flags_over_errors=float(kf[ka].sum() / tk[ka].sum()), mae_k=float(np.abs(kf[ka] - tk[ka]).mean()),
               rho_k=float(spearmanr(kf[ka], tk[ka]).statistic), zero_flag=float((kf[ka] == 0).mean()))
    if P is not None:
        wp = E.per_answer_auc(c.err, P, off, d['wk']); wp[~ans_eval] = np.nan
        out.update(post_within_auc=float(np.nanmean(wp)), est_prev=float(P[keep].mean()))
    out['_st'] = st
    return out


def label_truth(d):
    err = d['c'].err.astype(bool); keep = d['keep']
    return dict(true_prev=float(err[keep].mean()))


def boot_vs(d, st_a, st_b, B=None):
    Wb, inv, _ = E.boot_weights(d['c']); Wa = Wb[:, inv]
    return S8.boot(d['c'], st_a, st_b, Wa)['official']
