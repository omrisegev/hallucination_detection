"""Frozen recipe C4U-parisi-within-jaffe-cross-v1 (frozen 2026-11-07 by Omri: "Freeze C4.U now").

Do not edit. Any change to the inputs, groups, orientation, weights, votes, cross fit, count or flags is a new recipe
id. `freeze.py` checks this file's hash and its outputs on all 8 cells and refuses drift.

One cell = one PRM x one benchmark; everything is fitted on that cell's answers only (transductive, label-free).
Entry point: c4u(c, X, ab) on the inputs returned by load(bench, prm, rep).
Spec: RECIPE.md. Same arithmetic as review_after_stage4/lit_within/run.py:method(c, X, ab, flip=False, wmode='U');
freeze.py asserts rank and flags are bitwise equal to it.
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RECIPE_ID = 'C4U-parisi-within-jaffe-cross-v1'
RR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RR))
import rr_common as C  # noqa: E402
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402

_spec = importlib.util.spec_from_file_location('rr_within_run', RR / 'within_group_sml/run.py')
W = importlib.util.module_from_spec(_spec); sys.modules['rr_within_run'] = W; _spec.loader.exec_module(W)
E, M, SC = C.E, C.M, C.SC
load = W.load          # (bench, prm, rep) -> c, ans_eval, X, ab, wk; PRMBench uses rep 'R1', Socratic 'R0'


class RecipeFailure(RuntimeError):
    """The recipe has no fallback: fewer than 3 groups, or no group holding the PRM column."""


def c4u(c, X, ab):
    """X: n_steps x 18 (col 0 = answer-z PRM risk, col 1 = raw PRM p standardized, cols 2.. = 16 channels).
    ab: {1: raw p > .5} (absolute vote of col 1). Returns rank, flags, posterior and the fitted quantities."""
    off = c.off
    # 1. L-SML partition and score s, anchored on the PRM column.
    s, g, _ = C.lsml(X, X[:, 0])
    # 2. Votes (+1 = error): GAP per column after orienting by corr with s; col 1 absolute (p > .5).
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    # 3. C4 orientation of the continuous columns (col 0 never reoriented), then standardization.
    sign = np.array([1.] + [1. if np.corrcoef(X[:, j], s)[0, 1] >= 0 else -1. for j in range(1, X.shape[1])])
    Xo = np.column_stack([X[:, j] if sign[j] > 0 else -X[:, j] for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    # 4. One score and one vote per group, both with Parisi |u| weights (groups of >= 3; pairs/singletons equal).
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
    if len(VG) < 3 or ag is None:
        raise RecipeFailure(f'{len(VG)} groups, PRM group {ag}')
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    # 5. Cross-group spectral fit (Jaffe 2015) on the group votes, anchored on the PRM group.
    sp = M.spectral_binary(VG, anchor=ag)
    P = SC.posterior(VG, sp['psi'], sp['eta'], float(np.clip(sp['prevalence'], .01, .99)))
    # 6. Rank = sum_k w_k * group score, w_k = (logit psi_k + logit eta_k) / 2.
    rank = XG @ W.lw(sp['psi'], sp['eta'])
    # 7. Count per answer = round(sum of posterior), min 0; flags = top-k steps by rank.
    k = np.rint(np.add.reduceat(P, off[:-1])).astype(int)
    F = E.topk_flags(rank, off, k)
    return dict(rank=rank, flags=F, posterior=P, k=k, prevalence=float(sp['prevalence']), psi=sp['psi'],
                eta=sp['eta'], groups=gid, weights=ws, anchor_group=ag, c4_sign=sign, unassigned=int((g < 0).sum()))
