"""Factorial decomposition of the ProcessBench dev gain of the corrected global score (DEV ONLY).

Question: how much of PB dev +2.24 comes from the CONTENT of the three changed head-2 columns (2 chosen_surprisal,
11 realized_z, 12 realized_drv) and how much from the head-2 L-SML WEIGHTS / PARTITION that any change to them triggers?

Factor X (column content): original, real-table corrected, zero table, iid noise (5 seeds x {zero, real} table, drawn
exactly as redteam_C/part2_placebo.py draws them), 20 permuted tables (same generator as part2_placebo.py).
Factor W (head-2 weights): SynCal's w2 (= the fit on the original matrix) or the w2 refitted on each X.
Score = RankGauss_X(X) @ W. RankGauss reference = the dev matrix X itself, as every fit in the method does
(G.fit_maps). RankGauss is per column, so the 13 unchanged columns are identical in every X. Threshold count-matched
to SynCal (G.transfer, k = SynCal's dev count). Paired group bootstrap vs SynCal's frozen dev flags
(Pos.Boot(groups, 2000, 20261118), RA.score_flags, RA.diff_ci), as Stage 1 computed it.

Labels: only the dev replay npz (lab / sub / err / keep / group), which is what Stage 1 scored with. Every number
printed here uses dev labels (label-using diagnostics on dev, allowed). The test side is never read: G.full_pool,
C.labels and test FROZEN files are replaced by guards that raise. Noise streams skip the test-length draws by size
only (G.TEST_SIZES constant), so the dev noise equals part2_placebo.py's dev noise without loading any test data.

Run:  .venv/bin/python -B results/ssl_placebo_mechanism_v1_2026-12-02/factorial/factorial.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path('/Users/osegev/Desktop/hallucination_detection')
OUT = ROOT / 'results' / 'ssl_placebo_mechanism_v1_2026-12-02' / 'factorial'
SCRATCH = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
               '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad')
RC = SCRATCH / 'redteam_C'
TMP = SCRATCH / 'factorial_tmp'
sys.path.insert(0, str(RC))
import rt_common as C  # noqa: E402  loads the experiment's run.py as G (no predict/evaluate call)

G, Pos, L, D, R, RA = C.G, C.Pos, C.L, C.D, C.R, C.RA
Phase = R.Phase
EXP = C.EXP
BUNDLE = ROOT / 'local_cache' / 'rz_bundle_a424b15d'
COLS = Pos.COLS                                           # {'chosen_surprisal': 2, 'realized_z': 11, 'realized_drv': 12}
NAMES = list(L.N16)
SEED, DRAWS = 20261118, 2000
BLOCKS = {'trio_2_11_12': [2, 11, 12], 'col9_dominant_freq16': [9], 'col10_bocpd_p0': [10], 'cols_6_7_8': [6, 7, 8],
          'digits_13_14_15': [13, 14, 15], 'block_0_1_3_4_5': [0, 1, 3, 4, 5]}


# ------------------------------------------------------------------ test-side guards (in memory only)
def _forbidden(*args, **kwargs):
    raise RuntimeError('test side is off limits in this analysis')


G.full_pool = _forbidden
C.labels = _forbidden
_frozen_any = C.frozen


def frozen_dev(bench):
    return _frozen_any(bench, 'dev')


C.frozen = lambda bench, side: frozen_dev(bench) if side == 'dev' else _forbidden()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def r4(x):
    return None if x is None else round(float(x), 4)


# ------------------------------------------------------------------ fitting
def fit_free(X, act, off):
    """Exactly G.fit_maps (RankGauss on X itself, head 1 on r0_cols(X) for the sign, head-2 L-SML), plus the meta."""
    rg = L.RankGauss(X, act)
    x2 = rg(X, act)
    (s1, s2), (w1, w2), (m1, m2) = Phase.fit_maps(L.r0_cols(X, act, off), x2, 'lsml')
    return SimpleNamespace(x2=x2, s1=s1, s2=s2, w2=np.asarray(w2, float), K=int(m2['K']),
                           groups=[list(map(int, g)) for g in m2['groups']], fixed=False)


def lsml_linear_fixed(X, groups):
    """L.lsml_linear with a FIXED partition: the same frozen estimator (lsml_continuous_guarded via L.lsml) called
    through its own `groups=` argument; the weight reconstruction and checks are verbatim from L.lsml_linear."""
    c = np.full(X.shape[1], -1, int)
    for g, idx in enumerate(groups):
        c[np.asarray(idx, int)] = g
    assert (c >= 0).all(), 'partition must cover all 16 columns'
    s, d = L.lsml(X, None, groups=c)
    W = np.zeros(X.shape[1]); cw = np.asarray(d['cross_weights'], float)
    for g, (idx, w) in enumerate(d['group_weights']):
        W[np.asarray(idx, int)] += cw[g] * np.asarray(w, float)
    t = X @ W
    if np.corrcoef(t, s)[0, 1] < 0:
        W = -W; t = -t
    err = float(np.abs(t - s).max() / max(np.abs(s).max(), 1e-12))
    assert err < 1e-8, f'L-SML is not reproduced by its linear map (rel err {err})'
    return s, W, dict(K=int(d['K']), groups=[[int(i) for i in idx] for idx, _ in d['group_weights']])


def fit_fixed(free, groups):
    """As fit_free, but head 2 under a fixed partition. Reuses the free fit's RankGauss input (x2) and its free head-1
    score s1 (both depend on X only), which Phase.fit_maps uses for the sign orientation of head 2."""
    s2, w2, m2 = lsml_linear_fixed(free.x2, groups)
    if np.corrcoef(free.s1, s2)[0, 1] < 0:
        s2, w2 = -s2, -w2
    return SimpleNamespace(x2=free.x2, s1=free.s1, s2=s2, w2=np.asarray(w2, float), K=m2['K'], groups=m2['groups'],
                           fixed=True)


def canon(groups):
    return sorted(sorted(int(i) for i in g) for g in groups)


# ------------------------------------------------------------------ one benchmark
class Bench:
    def __init__(self, bench, transform):
        self.bench, self.tr = bench, transform
        path = Pos.REPLAY / f'{bench}_dev.npz'
        with np.load(path, allow_pickle=False) as z:
            self.z = {k: z[k] for k in z.files}
        z = self.z
        self.fz = frozen_dev(bench)
        assert np.array_equal(self.fz['uids'], z['uids']) and np.array_equal(self.fz['off'], z['off'])
        self.off, self.act, self.raw = z['off'], z['act'].astype(bool), z['raw']
        self.pool = SimpleNamespace(off=self.off, pos=np.arange(self.off[-1]) - np.repeat(self.off[:-1], np.diff(self.off)))
        self.data = SimpleNamespace(bench=bench, off=self.off, lab=z['lab'], sub=z['sub'], err=z['err'].astype(bool),
                                    keep=z['keep'].astype(bool))
        self.boot = Pos.Boot(z['group'], draws=DRAWS, seed=SEED)
        self.metric = 'F1' if bench == 'processbench' else 'PRMScore'
        self.gap = self.fz['gap'].astype(bool)
        self.syn_flags = self.fz['syncal_frozen'].astype(bool)
        self.k = G.syncal_count(bench, self.syn_flags, self.off)
        self.positive = (self.data.lab >= 0) if bench == 'processbench' else (G.counts(self.data.err, self.off) > 0)
        self.syn_score = self.score(self.syn_flags)
        self.cache = {}

    def score(self, flags):
        pred = L.pb_predict(flags, self.off)
        return RA.score_flags(self.data, flags, self.boot.W, self.boot.gi, pred), pred

    def cell(self, x2, w, label):
        """Score = x2 @ w, count-matched threshold, metric + paired CI vs SynCal frozen."""
        s = x2 @ w
        tau, flags, info = G.transfer(self.bench, self.gap, s, self.k, self.off)
        sc, pred = self.score(flags)
        out = dict(label=label, metric=sc[self.metric], vs_syncal=RA.diff_ci(sc, self.syn_score[0], self.metric),
                   tau=tau, achieved=info['achieved'], tie=info['tie'],
                   answer_auc=float(G.answer_auc(G.answer_max(self.gap, s, self.off), self.positive)),
                   sign_ok=bool(np.corrcoef(s, self.s1_orig)[0, 1] > 0))
        if self.bench == 'processbench':
            err = self.data.lab >= 0
            out.update(exact=int((err & (pred == self.data.lab)).sum()), clean=int((~err & (pred < 0)).sum()),
                       opened=int((pred >= 0).sum()), err_acc=sc['err_acc'], clean_acc=sc['clean_acc'])
        else:
            out.update(n_flags=int(flags.sum()), TPR_err=sc['TPR_err'], FPR_err=sc['FPR_err'])
        self.cache[label] = sc
        return out, flags, s

    def contrast(self, a, b):
        return RA.diff_ci(self.cache[a], self.cache[b], self.metric)


def make_variants(B, perms):
    """X variants. Noise: part2_placebo.py's stream (default_rng(1000 + seed); per column a dev draw, then a draw of
    the test length that is discarded here, so the dev noise is identical without reading anything from test)."""
    raw, pool, tr = B.raw, B.pool, B.tr
    real = {n: tr.pos_table(raw[:, j], pool) for n, j in COLS.items()}
    zero = {n: {j: 0.0 for j in range(10)} for n in COLS}
    X = dict(orig=raw, real=R.center(raw, pool, real, tr), zero=R.center(raw, pool, zero, tr))
    n_test_steps = G.TEST_SIZES[B.bench][1]
    for seed in range(5):
        nr = np.random.default_rng(1000 + seed)
        rd_ = raw.copy()
        for j in COLS.values():
            rd_[:, j] = nr.standard_normal(len(rd_))
            nr.standard_normal(n_test_steps)          # test-length draw of part2_placebo.py, discarded
        X[f'noise{seed}_zero'] = R.center(rd_, pool, zero, tr)
        X[f'noise{seed}_real'] = R.center(rd_, pool, real, tr)
    for i, p in enumerate(perms):
        tab = {n: {j: real[n][int(p[j])] for j in range(10)} for n in COLS}
        X[f'perm{i:02d}'] = R.center(raw, pool, tab, tr)
    return X, real


def run_bench(bench, transform, perms, ref_tables, result_dev, placebo):
    t0 = time.time()
    B = Bench(bench, transform)
    z, fz, M = B.z, B.fz, B.metric
    rec = dict(n_answers=int(len(B.off) - 1), n_steps=int(B.off[-1]), n_groups=int(len(B.boot.u)), k=B.k, checks=[])

    # ---------------- parity: SynCal
    s2_orig = z['head2_input'] @ z['weights2']
    np.testing.assert_allclose(s2_orig, z['score2'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(s2_orig, fz['score_original'], atol=1e-12, rtol=0)
    assert np.array_equal(B.syn_flags, z['flags_final'].astype(bool))
    assert np.array_equal(B.syn_flags, B.gap & (s2_orig > G.TAU[bench]))
    syn_metric = B.syn_score[0][M]
    assert abs(syn_metric - result_dev[bench]['arms']['syncal_frozen'][M]) < 1e-9, syn_metric
    if bench == 'processbench':
        assert abs(C.pb_f1_indep(C.first_flag(B.syn_flags, B.off), B.data.lab, B.data.sub) - syn_metric) < 1e-9
    else:
        assert abs(C.prmscore_indep(B.data.err, B.syn_flags, B.data.keep) - syn_metric) < 1e-9
    rec['checks'].append(f'SynCal dev {M} {syn_metric:.4f} = RESULT_DEV.json and independent metric')

    # ---------------- variants and free fits
    X, real = make_variants(B, perms)
    ref = ref_tables[f'{bench}/dev/T1_pos_median']
    for name, short in zip(COLS, ('cs', 'rz', 'rd')):
        exp = {int(k): v for k, v in ref[short].items()}
        assert real[name].keys() == exp.keys() and max(abs(real[name][k] - exp[k]) for k in exp) < 1e-10
    rec['checks'].append('real position table equals the transferred TABLES.json (T1_pos_median)')
    fits = {}
    for name, Xm in X.items():
        fits[name] = fit_free(Xm, B.act, B.off)
    orig = fits['orig']
    np.testing.assert_allclose(orig.w2, z['weights2'], atol=1e-10, rtol=0)
    np.testing.assert_allclose(orig.s2, z['score2'], atol=1e-9, rtol=0)
    np.testing.assert_allclose(orig.x2, z['head2_input'], atol=1e-12, rtol=0)
    B.s1_orig = orig.s1
    rec['checks'].append('free refit on the original dev matrix reproduces SynCal w2, score2 and head2_input')
    gm = G.fit_maps(X['real'], B.act, B.off, 'lsml')
    np.testing.assert_allclose(gm.s2, fits['real'].s2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(fits['real'].s2, fz['score_corrected'], atol=1e-9, rtol=0)
    rec['checks'].append('real-table refit equals G.fit_maps and the frozen score_corrected (<1e-9)')

    rec['fits'] = {n: dict(K=f.K, groups=f.groups, w2=[r4(v) for v in f.w2], w2_l2=r4(np.linalg.norm(f.w2)))
                   for n, f in fits.items() if not n.startswith('perm')}
    rec['fits_perm'] = {n: dict(K=f.K, groups=canon(f.groups), w9=r4(f.w2[9]), w10=r4(f.w2[10]),
                                digits=r4(f.w2[13:].mean()), trio=[r4(v) for v in f.w2[[2, 11, 12]]])
                        for n, f in fits.items() if n.startswith('perm')}

    # ---------------- diagonal (each X with its own refit) = parity with Stage 1 and part2_placebo.py
    W = {n: f.w2 for n, f in fits.items()}
    diag = {}
    for n in X:
        out, flags, s = B.cell(fits[n].x2, W[n], f'X={n}|W={n}')
        diag[n] = out
        if n == 'real':
            assert np.array_equal(flags, fz['corrected_global'].astype(bool)), 'corrected_global flags not reproduced'
            exp = result_dev[bench]['deltas']['corrected_global_vs_syncal_frozen']
            assert abs(out['metric'] - result_dev[bench]['arms']['corrected_global'][M]) < 1e-9
            assert abs(out['vs_syncal']['delta'] - exp['delta']) < 1e-9
            assert np.allclose(out['vs_syncal']['ci'], exp['ci'], atol=1e-9)
            rec['checks'].append(f'corrected arm dev {M} {out["metric"]:.4f}, delta {out["vs_syncal"]["delta"]:+.4f} '
                                 f'CI {out["vs_syncal"]["ci"]} = RESULT_DEV.json; flags = frozen corrected_global')
    # placebo parity vs red-team part2_placebo.json (dev values only)
    pr = placebo['benchmarks'][bench]
    assert abs(diag['zero']['vs_syncal']['delta'] - pr['zero']['dev']['delta']) < 1e-9
    for o in pr['noise']:
        n = f"noise{o['seed']}_{'zero' if o['kind'] == 'noise_zero_table' else 'real'}"
        assert abs(diag[n]['vs_syncal']['delta'] - o['dev']['delta']) < 1e-9, (n, diag[n]['vs_syncal'], o['dev'])
        assert np.allclose(W[n], o['w2'], atol=1e-9), n
    for i, o in enumerate(pr['permuted']):
        assert o['perm'] == perms[i].tolist()
        assert abs(diag[f'perm{i:02d}']['vs_syncal']['delta'] - o['dev']['delta']) < 1e-9
    rec['checks'].append('zero, 10 noise and 20 permuted arms reproduce part2_placebo.json dev deltas and w2 (<1e-9)')
    rec['diagonal'] = diag

    # ---------------- factorial grid over the core X and W
    core = ['orig', 'real', 'zero'] + [f'noise{s}_{t}' for s in range(5) for t in ('zero', 'real')]
    grid = {}
    for xn in core:
        for wn in core:
            lab = f'X={xn}|W={wn}'
            grid[lab] = diag[xn] if xn == wn else B.cell(fits[xn].x2, W[wn], lab)[0]
    # permuted tables: their own fit, their weights on the original / real content, their content with SynCal / real W
    perm_cells = {}
    for i in range(len(perms)):
        pn = f'perm{i:02d}'
        perm_cells[pn] = dict(own=diag[pn],
                              orig_X_perm_W=B.cell(fits['orig'].x2, W[pn], f'X=orig|W={pn}')[0],
                              perm_X_syncal_W=B.cell(fits[pn].x2, W['orig'], f'X={pn}|W=orig')[0],
                              real_X_perm_W=B.cell(fits['real'].x2, W[pn], f'X=real|W={pn}')[0],
                              perm_X_real_W=B.cell(fits[pn].x2, W['real'], f'X={pn}|W=real')[0])
    rec['grid'] = grid
    rec['perm_cells'] = perm_cells

    # 2x2 contrasts (paired, same bootstrap draws)
    o, rl = 'X=orig|W=orig', 'X=real|W=real'
    rec['two_by_two'] = {
        'orig_X_syncal_W_transfer_vs_syncal_frozen': RA.diff_ci(B.cache[o], B.syn_score[0], M),
        'weight_effect_at_orig_content (X=orig: W=real - W=syncal)': B.contrast('X=orig|W=real', o),
        'weight_effect_at_real_content (X=real: W=real - W=syncal)': B.contrast(rl, 'X=real|W=orig'),
        'content_effect_at_syncal_W (W=syncal: X=real - X=orig)': B.contrast('X=real|W=orig', o),
        'content_effect_at_real_W (W=real: X=real - X=orig)': B.contrast(rl, 'X=orig|W=real'),
        'content_effect_at_zero_W (W=zero: X=real - X=orig)': B.contrast('X=real|W=zero', 'X=orig|W=zero'),
        'zero_table: weight_effect_at_orig (X=orig: W=zero - W=syncal)': B.contrast('X=orig|W=zero', o),
        'zero_table: content_effect_at_syncal_W (X=zero - X=orig)': B.contrast('X=zero|W=orig', o),
        'real_vs_zero_content_at_real_W (W=real: X=real - X=zero)': B.contrast(rl, 'X=zero|W=real'),
    }
    for s_ in range(5):
        for t in ('zero', 'real'):
            n = f'noise{s_}_{t}'
            rec['two_by_two'][f'{n}: weight_effect_at_orig (X=orig: W={n} - W=syncal)'] = B.contrast(f'X=orig|W={n}', o)
            rec['two_by_two'][f'{n}: real_content_minus_orig_at_its_W (W={n}: X=real - X=orig)'] = \
                B.contrast(f'X=real|W={n}', f'X=orig|W={n}')

    # ---------------- weight-swap decomposition (fitted w2 are unit L2; spliced vectors are used as spliced: the
    # count-matched threshold makes the flags invariant to a positive rescale, so only the direction matters)
    swaps = {}
    for donor in ('real', 'zero', 'noise0_zero', 'noise0_real', 'noise2_zero'):
        for content in ('orig', 'real'):
            key = f'donor={donor}|X={content}'
            rows = {}
            x2 = fits[content].x2
            for bname, idx in BLOCKS.items():
                fwd = W['orig'].copy(); fwd[idx] = W[donor][idx]
                rev = W[donor].copy(); rev[idx] = W['orig'][idx]
                rows[bname] = dict(
                    syncal_W_with_donor_block=B.cell(x2, fwd, f'swapF|{key}|{bname}')[0],
                    donor_W_with_syncal_block=B.cell(x2, rev, f'swapR|{key}|{bname}')[0])
            # all six blocks replaced = the donor itself; sanity of the partition of indices
            assert sorted(sum(BLOCKS.values(), [])) == list(range(16))
            rows['endpoints'] = dict(syncal_W=B.cell(x2, W['orig'], f'end|{key}|syncal')[0],
                                     donor_W=B.cell(x2, W[donor], f'end|{key}|donor')[0])
            swaps[key] = rows
    # weight edits without refit: SynCal w2 with blocks set to 0
    edits = {}
    for label, idx in (('zero_trio', [2, 11, 12]), ('zero_col9', [9]), ('zero_col10', [10]), ('zero_col9_10', [9, 10]),
                       ('zero_trio_col9', [2, 11, 12, 9]), ('zero_digits', [13, 14, 15])):
        for content in ('orig', 'real'):
            w = W['orig'].copy(); w[idx] = 0.
            edits[f'{label}|X={content}'] = B.cell(fits[content].x2, w, f'edit|{label}|X={content}')[0]
    rec['weight_swaps'] = swaps
    rec['weight_edits'] = edits

    # ---------------- fixed partition (same estimator through its groups= argument)
    P = {n: fits[n].groups for n in ('orig', 'real', 'zero')}
    fixed = {}
    par = fit_fixed(fits['orig'], P['orig'])
    np.testing.assert_allclose(par.w2, W['orig'], atol=1e-9, rtol=0)
    np.testing.assert_allclose(par.s2, fits['orig'].s2, atol=1e-9, rtol=0)
    par2 = fit_fixed(fits['real'], P['real'])
    np.testing.assert_allclose(par2.w2, W['real'], atol=1e-9, rtol=0)
    for n in ('noise0_zero', 'noise1_zero', 'zero'):
        parn = fit_fixed(fits[n], fits[n].groups)
        np.testing.assert_allclose(parn.w2, W[n], atol=1e-9, rtol=0)
    rec['checks'].append('fixed-partition fit with a fit\'s own partition reproduces its free w2 (orig, real, zero, '
                         'noise0_zero, noise1_zero; <1e-9)')
    plan = [('real', 'orig'), ('zero', 'orig'), ('orig', 'real'), ('orig', 'zero'), ('zero', 'real'), ('real', 'zero')]
    plan += [(f'noise{s}_{t}', 'orig') for s in range(5) for t in ('zero', 'real')]
    plan += [('orig', f'noise{s}_{t}') for s in range(5) for t in ('zero', 'real')]
    plan += [(f'perm{i:02d}', 'orig') for i in range(len(perms))]
    for xn, pn in plan:
        f = fit_fixed(fits[xn], fits[pn].groups)
        out = B.cell(f.x2, f.w2, f'fixed|X={xn}|P={pn}')[0]
        out.update(partition_of=pn, K=f.K, w2=[r4(v) for v in f.w2])
        fixed[f'X={xn}|partition={pn}'] = out
    rec['fixed_partition'] = fixed

    # ---------------- RankGauss reference sensitivity (one cell): the three corrected columns RankGauss-ed against
    # the ORIGINAL columns' reference instead of their own (13 other columns identical either way)
    rg_orig = L.RankGauss(B.raw, B.act)
    x2_mis = rg_orig(X['real'], B.act)
    rec['rankgauss_sensitivity'] = dict(
        note='X=real with the original-matrix RankGauss reference (a units mismatch for cols 2, 11, 12)',
        syncal_W=B.cell(x2_mis, W['orig'], 'rgmis|X=real|W=orig')[0],
        real_W=B.cell(x2_mis, W['real'], 'rgmis|X=real|W=real')[0],
        unchanged_cols_identical=bool(np.array_equal(np.delete(x2_mis, [2, 11, 12], 1),
                                                     np.delete(fits['real'].x2, [2, 11, 12], 1))))
    rec['syncal'] = dict(metric=syn_metric, **({'exact': int(((B.data.lab >= 0) & (L.pb_predict(B.syn_flags, B.off) == B.data.lab)).sum()),
                                                'clean': int(((B.data.lab < 0) & (L.pb_predict(B.syn_flags, B.off) < 0)).sum())}
                                               if bench == 'processbench' else {'n_flags': int(B.syn_flags.sum())}),
                         answer_auc=float(G.answer_auc(G.answer_max(B.gap, s2_orig, B.off), B.positive)))
    rec['seconds'] = time.time() - t0
    return rec


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return float(x)
    return x


def main():
    t0 = time.time()
    inputs = [Pos.REPLAY / 'processbench_dev.npz', Pos.REPLAY / 'prmbench_dev.npz',
              EXP / 'FROZEN_processbench_dev.npz', EXP / 'FROZEN_prmbench_dev.npz', EXP / 'run.py', EXP / 'RESULT_DEV.json',
              BUNDLE / 'code.zip', BUNDLE / 'frozen/token_level/TABLES.json', RC / 'part2_placebo.json', RC / 'rt_common.py',
              Path(Phase.__file__), Path(L.__file__), Path(L.FU.__file__)]
    hashes = {str(p): sha(p) for p in inputs}
    sealed = dict(line.split()[::-1] for line in (RC / 'SHA256.txt').read_text().splitlines() if line.strip())
    for p, h in hashes.items():
        rel = str(Path(p).relative_to(ROOT)) if str(p).startswith(str(ROOT)) else None
        if rel in sealed:
            assert sealed[rel] == h, rel
    result_dev = json.loads((EXP / 'RESULT_DEV.json').read_text())['benchmarks']
    placebo = json.loads((RC / 'part2_placebo.json').read_text())
    ref_tables = json.loads((BUNDLE / 'frozen/token_level/TABLES.json').read_text())
    rng = np.random.default_rng(20261202)                  # part2_placebo.py permutation generator
    perms = []
    while len(perms) < 20:
        p = rng.permutation(10)
        if not np.array_equal(p, np.arange(10)):
            perms.append(p)
    assert [p.tolist() for p in perms] == placebo['perms']
    out = dict(scope='DEV ONLY, label-using diagnostics; no test file, test label or test metric touched',
               inputs_sha256=hashes, names=NAMES, blocks=BLOCKS, perms=[p.tolist() for p in perms], benchmarks={})
    TMP.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=TMP, prefix='fact-') as tmp:
        _, transform = Pos.load_transforms(BUNDLE / 'code.zip', Path(tmp))
        for bench in ('processbench', 'prmbench'):
            out['benchmarks'][bench] = run_bench(bench, transform, perms, ref_tables, result_dev, placebo)
            print(bench, 'done', round(out['benchmarks'][bench]['seconds'], 1), 's', flush=True)
            for c_ in out['benchmarks'][bench]['checks']:
                print('  PASS', c_, flush=True)
    out['seconds'] = time.time() - t0
    (OUT / 'FACTORIAL_RESULT.json').write_text(json.dumps(jsonable(out), indent=1, allow_nan=False) + '\n')
    print('wrote', OUT / 'FACTORIAL_RESULT.json', round(out['seconds'], 1), 's')


if __name__ == '__main__':
    main()
