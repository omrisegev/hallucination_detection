"""Partition-stability diagnostics for the SynCal global head (head 2). DEV SIDE ONLY.

Reuses the red-team loader (redteam_C/rt_common.py, imported read-only) for the experiment module G and the
independent metric functions. Dev labels come ONLY from the dev replay npz (results/ssl_feature_diagnostics_v1_2026-11-26/
replay/{bench}_dev.npz), never from rt_common.labels(), because D.load_pool reads the gold labels of every answer
(test included) before subsetting. Nothing here opens a test file. Run with  .venv/bin/python -B .
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RC = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
          '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/redteam_C')
TMP = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
           '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/partition_stability_tmp')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(RC))
import rt_common as C  # noqa: E402  (loads run.py as G; no test data are touched at import)

G, Pos, L, D, R = C.G, C.Pos, C.L, C.D, C.R
Phase = R.Phase
FU = L.FU
NAMES = list(L.N16)
TRIO = (2, 11, 12)
DIGITS = (13, 14, 15)
BUNDLE = C.ROOT / 'local_cache' / 'rz_bundle_a424b15d'
TEST_STEPS = {'processbench': 12994, 'prmbench': 46610}   # run.py TEST_SIZES; used only to replay the red-team RNG stream


def load_dev(bench):
    """Dev raw matrix, frozen SynCal dev arrays and dev-only labels."""
    with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    fd = C.frozen(bench, 'dev')
    assert np.array_equal(fd['uids'].astype(str), d['uids'].astype(str)) and np.array_equal(fd['off'], d['off'])
    lab = SimpleNamespace(bench=bench, off=d['off'], lab=d['lab'], sub=d['sub'], err=d['err'].astype(bool),
                          keep=d['keep'].astype(bool), group=d['group'])
    return SimpleNamespace(bench=bench, z=d, raw=d['raw'], act=d['act'].astype(bool), off=d['off'],
                           gap=fd['gap'].astype(bool), syn=fd['syncal_frozen'].astype(bool), fd=fd, lab=lab,
                           group=d['group'].astype(str))


def metric(bench, flags, lab):
    if bench == 'processbench':
        return C.pb_f1_indep(C.first_flag(flags, lab.off), lab.lab, lab.sub)
    return C.prmscore_indep(lab.err, flags, lab.keep)


def pb_parts(flags, lab):
    pred = C.first_flag(flags, lab.off)
    error = lab.lab >= 0
    return dict(exact=int((error & (pred == lab.lab)).sum()), clean=int((~error & (pred < 0)).sum()),
                opened=int((pred >= 0).sum()))


def canon(groups):
    """Canonical partition: sorted members, groups ordered by smallest member (dropped views excluded)."""
    return tuple(sorted(tuple(sorted(int(i) for i in g)) for g in groups))


def canon_from_c(c):
    c = np.asarray(c)
    return canon([np.flatnonzero(c == g).tolist() for g in np.unique(c[c >= 0])])


def pstr(p):
    return '|'.join(','.join(map(str, g)) for g in p)


def head2_fit(x2, s1, groups=None):
    """The frozen head-2 L-SML on the (RankGauss) input x2, with Phase.fit_maps' sign rule (corr with head 1 s1).
    Returns w2 (16), s2, K, canonical partition, and the per-group decomposition (cross weight, within weights).
    groups (int array, length 16) forces a partition (lsml_continuous's documented groups= seam); None = frozen rule."""
    s, d = L.lsml(x2, groups=None if groups is None else np.asarray(groups, int))
    W = np.zeros(x2.shape[1]); cw = np.asarray(d['cross_weights'], float)
    for g, (idx, w) in enumerate(d['group_weights']):
        W[np.asarray(idx, int)] += cw[g] * np.asarray(w, float)
    t = x2 @ W
    if np.corrcoef(t, s)[0, 1] < 0:          # lsml_linear's flip
        W = -W; t = -t
    assert float(np.abs(t - s).max() / max(np.abs(s).max(), 1e-12)) < 1e-8
    sign = 1. if np.corrcoef(s1, t)[0, 1] >= 0 else -1.   # Phase.fit_maps' flip
    W = W * sign; t = t * sign
    groups = [[int(i) for i in idx] for idx, _ in d['group_weights']]
    return SimpleNamespace(w2=W, s2=t, K=int(d['K']), part=canon(groups), groups=groups,
                           cross=cw.tolist(), within=[np.asarray(w, float).tolist() for _, w in d['group_weights']],
                           residual=float(d['residual']), diag=d['grouping_diag'], dropped=d.get('dropped_constant', []))


def head1_score(raw, act, off):
    s1, w1, m1 = L.lsml_linear(L.r0_cols(raw, act, off))
    return s1


def curve(x2):
    """Residual curve of detect_dependent_groups (method='residual', unit loadings, K = 2..8)."""
    X = [x2[:, j] for j in range(x2.shape[1])]
    sd = x2.std(0)
    keep = np.flatnonzero(sd > 1e-9)
    X = [x2[:, j] for j in keep]
    K, c, resid, s, cur, diag = FU.detect_dependent_groups(X, return_curve=True, return_diag=True)
    out = []
    for k, r, cc in cur:
        full = np.full(x2.shape[1], -1); full[keep] = cc
        out.append(dict(K=int(k), residual=float(r), part=canon_from_c(full)))
    return dict(K=int(K), residual=float(resid), curve=out, gap_rel=diag['residual_gap_rel'])


def pb_count_flags(bench, gap, score, k, off):
    tau, flags, info = G.transfer(bench, gap, score, k, off)
    return tau, flags, info


def save(path, obj):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, (np.integer, np.bool_)):
            return x.item()
        if isinstance(x, (float, np.floating)):
            return float(x) if np.isfinite(x) else None
        return x
    Path(path).write_text(json.dumps(clean(obj), indent=1) + '\n')


def part_to_c(part, m=16):
    c = np.full(m, -1, int)
    for g, idx in enumerate(part):
        c[list(idx)] = g
    assert (c >= 0).all()
    return c


def posns(off):
    return SimpleNamespace(off=off, pos=np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off)))


def named_arm_matrices(bench, dv, transform):
    """Dev matrices of the red-team arms (part2_placebo.py), rebuilt on dev only.
    The noise arms replay the red-team RNG stream exactly: per column a dev draw, then a test-length draw that is
    discarded (only its length, run.py TEST_SIZES, is used; no test data are read)."""
    pool = posns(dv.off)
    real = {n: transform.pos_table(dv.raw[:, j], pool) for n, j in Pos.COLS.items()}
    zero = {n: {j: 0.0 for j in range(10)} for n in Pos.COLS}
    arms = {'original': dv.raw.copy(), 'real_table': R.center(dv.raw, pool, real, transform),
            'zero_table': R.center(dv.raw, pool, zero, transform)}
    rng = np.random.default_rng(20261202)
    perms = []
    while len(perms) < 20:
        p = rng.permutation(10)
        if not np.array_equal(p, np.arange(10)):
            perms.append(p)
    for i, p in enumerate(perms):
        tab = {n: {j: real[n][int(p[j])] for j in range(10)} for n in Pos.COLS}
        arms[f'perm{i:02d}'] = R.center(dv.raw, pool, tab, transform)
    for seed in range(5):
        nr = np.random.default_rng(1000 + seed)
        rd_ = dv.raw.copy()
        for j in Pos.COLS.values():
            rd_[:, j] = nr.standard_normal(len(rd_))
            nr.standard_normal(TEST_STEPS[bench])           # discarded test-length draw (stream alignment only)
        arms[f'noise{seed}_zero_table'] = R.center(rd_, pool, zero, transform)
        arms[f'noise{seed}_real_table'] = R.center(rd_, pool, real, transform)
    return arms, dict(real=real, perms=[p.tolist() for p in perms])


def group_bootstrap_rows(group, off, rng):
    """Resample question groups with replacement; return answer indices (with multiplicity) and row indices."""
    u, inv = np.unique(group, return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(u))]
    draw = rng.integers(0, len(u), len(u))
    answers = np.concatenate([members[j] for j in draw])
    rows = np.concatenate([np.arange(off[a], off[a + 1]) for a in answers])
    new_off = np.r_[0, np.cumsum(np.diff(off)[answers])].astype(int)
    return answers, rows, new_off
