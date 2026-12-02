"""Full-answer clean-host calibration study: shared code (PROTOCOL.md). Dev side only.

Reused by import, never edited: the prefix clean-host study's lib.py (archived modules G, A, L, RA, Pos, Phase; the
vectorized prefix calibrator PseudoCal, RealEval, folds, summary), phase1.py (features, pool_original), the Dec 1
run.py (center, through G.R), the Nov 26 run.py (A.calibrate, A.prefixes). Run with `.venv/bin/python -B`.

Nothing here reads a correctness field except `dev_labels`, which reads lab / err / keep from the dev replay file
(the label source of Steps 534-535). It is called only by the parity gates (existing arms) and by the Stage B study.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / 'results'
CLEAN_HOST = RES / 'ssl_clean_host_calibration_v1_2026-12-02'
OUT = HERE / 'out'
BUNDLE = ROOT / 'local_cache' / 'rz_bundle_a424b15d'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


X = load('clean_host_lib', CLEAN_HOST / 'lib.py')
G, A, L, RA, Pos, Phase = X.G, X.A, X.L, X.RA, X.Pos, X.Phase
R, D = G.R, Phase.D
BENCHES, SUBSETS, GRID = X.BENCHES, X.SUBSETS, X.GRID
BOOT_SEED, BOOT_DRAWS, RECAL_DRAWS, STUDY_SEED = X.BOOT_SEED, X.BOOT_DRAWS, X.RECAL_DRAWS, X.STUDY_SEED
TAU_ORIG, TAU_CORR = X.TAU_ORIG, X.TAU_CORR
SCORES = ('original', 'corrected')
SHORT = dict(chosen_surprisal='cs', realized_z='rz', realized_drv='rd')
# Step 530 (results/pb_f1_search_v1/agents/agentP4/out): 'prefix design full', EXPLORE1 point estimate and EVAL.json
STEP530_FULL = {'processbench': dict(n_pairs=2111, beta=.49, tau=1.8114, pseudo=26.013, zero_flag_share=.4106,
                                     keep_share=.4951, real=43.108, parent_wrong_share=.6457),
                'prmbench': dict(n_pairs=6907, beta=.45, tau=3.0275, pseudo=53.779, zero_flag_share=.359,
                                 keep_share=.4488, real=65.831, parent_wrong_share=.8656)}
SYNCAL_REAL = {'processbench': 43.6362, 'prmbench': 68.9099}       # Step 530 PARITY.json (rounded)

sha, npz, seg_max, rnd, jsonable = X.sha, X.npz, X.seg_max, X.rnd, X.jsonable


def posns(off):
    return SimpleNamespace(off=off, pos=np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off)))


# ===================================================================================================== real dev
def real_dev(bench):
    """Label-free real dev arrays: Phase.features (FEATURE_KEYS only) and the frozen dev scores and flags."""
    z = Phase.features(bench)
    fro = npz(X.EXP / f'FROZEN_{bench}_dev.npz')
    assert np.array_equal(z['uids'].astype(str), fro['uids'].astype(str)) and np.array_equal(z['off'], fro['off'])
    assert np.array_equal(z['flags_gap'].astype(bool), fro['gap'].astype(bool))
    assert np.array_equal(z['flags_final'].astype(bool), fro['syncal_frozen'].astype(bool))
    off = z['off']
    return SimpleNamespace(bench=bench, z=z, uids=z['uids'].astype(str), off=off, n=len(off) - 1,
                           group=z['group'], sub=z['sub'].astype(str), raw=z['raw'], act=z['act'],
                           gap=fro['gap'].astype(bool),
                           score=dict(original=fro['score_original'], corrected=fro['score_corrected']),
                           frozen=dict(original=fro['syncal_frozen'].astype(bool),
                                       corrected=fro['corrected_global_recalibrated'].astype(bool)))


def dev_labels(real):
    """lab / err / keep of the dev answers (dev replay file; dev only). Returns a labelled copy of `real`."""
    with np.load(X.REPLAY / f'{real.bench}_dev.npz', allow_pickle=False) as rep:
        assert np.array_equal(rep['uids'].astype(str), real.uids) and np.array_equal(rep['off'], real.off)
        lab, err, keep = rep['lab'], rep['err'].astype(bool), rep['keep'].astype(bool)
    out = SimpleNamespace(**vars(real))
    out.lab, out.err, out.keep = lab, err, keep
    return out


# ===================================================================================================== scoring maps
class Heads:
    """The frozen SynCal heads and the frozen corrected global score, as functions of a pool's raw matrix.
    Head 1 / GAP: per-answer z of the 16 channels (L.r0_cols) @ frozen weights1, GAP rule. Original score:
    RankGauss fitted on the dev raw matrix @ frozen weights2. Corrected score: columns 2, 11, 12 replaced by
    answer-z minus the dev position-median table (bucket min(pos, 9)), RankGauss of the corrected dev matrix @ the
    corrected head-2 weights (the same maps as FROZEN score_corrected; head 2 is not refitted here)."""

    def __init__(self, real, transform):
        z = real.z
        self.z, self.transform = z, transform
        self.rg0 = L.RankGauss(z['raw'], z['act'])
        dev = posns(real.off)
        self.table = {name: transform.pos_table(z['raw'][:, j], dev) for name, j in Pos.COLS.items()}
        ref = json.loads((BUNDLE / 'frozen/token_level/TABLES.json').read_text())[f'{real.bench}/dev/T1_pos_median']
        for name in Pos.COLS:
            exp = {int(k): v for k, v in ref[SHORT[name]].items()}
            assert self.table[name].keys() == exp.keys()
            assert max(abs(self.table[name][k] - exp[k]) for k in exp) < 1e-10, name
        m_dev = R.center(z['raw'], dev, self.table, transform)
        self.maps = G.fit_maps(m_dev, real.act, real.off, 'lsml')
        self.checks = dict(table_vs_TABLES_json='max abs diff < 1e-10',
                           corrected_fit_vs_frozen=float(np.abs(self.maps.s2 - real.score['corrected']).max()))
        assert self.checks['corrected_fit_vs_frozen'] < 1e-9

    def __call__(self, raw, act, off):
        gap = L.gap_flags(L.r0_cols(raw, act, off) @ self.z['weights1'], off)
        s_orig = self.rg0(raw, act) @ self.z['weights2']
        s_corr = self.maps.rg(R.center(raw, posns(off), self.table, self.transform), act) @ self.maps.w2
        return gap, dict(original=s_orig, corrected=s_corr)


# ===================================================================================================== pairs
def build_pairs(real, heads):
    """Full-answer pairs in the order of the archived prefix pairs (V3 then V4 children with k >= 1).
    Pseudo-clean = the parent's real full answer; pseudo-wrong = the child's full answer, pseudo first error = k.
    Also rebuilds Step 530's 'full' design through A.prefixes (prefix = whole answer, with its realized_z
    restandardization) for the historical parity gate. Label-free."""
    bench, z = real.bench, real.z
    split = json.loads((Phase.REPLAY / 'dev_inputs/inputs/SPLIT.json').read_text())
    c = Phase.pool_original(bench, z)
    n_real = np.diff(real.off)
    meta = dict(fam=[], k=[], pj=[], cj=[], child_uid=[])
    child = dict(gap=[], original=[], corrected=[], len=[])
    items_c, items_w = [], []
    for fam in ('V3', 'V4'):
        v = D.load_pool(Phase.OLD / 'inputs', bench, fam, split)
        assert set(v.side) == {'dev'}
        v, dropped = RA.aligned(v, c)
        assert dropped == 0
        pj = RA.parent_index(v, c)
        raw_v = D.readout(v)
        gap_v, s_v = heads(raw_v, v.act, v.off)
        for j in range(v.n):
            k = int(v.k[j])
            if k < 1:
                continue
            a, b = v.off[j], v.off[j + 1]
            assert b - a == n_real[pj[j]] and k < b - a
            meta['fam'].append(fam); meta['k'].append(k); meta['pj'].append(int(pj[j])); meta['cj'].append(j)
            meta['child_uid'].append(str(v.uids[j]))
            child['gap'].append(gap_v[a:b]); child['original'].append(s_v['original'][a:b])
            child['corrected'].append(s_v['corrected'][a:b]); child['len'].append(b - a)
            items_c.append((c, int(pj[j]), int(n_real[pj[j]] - 1)))
            items_w.append((v, j, int(b - a - 1)))
    fam, k, pj = np.array(meta['fam']), np.array(meta['k']), np.array(meta['pj'])
    n = len(k)
    syn = npz(X.SYN / f'{bench}_SYNTHETIC.npz')
    assert np.array_equal(real.uids[pj], syn['parent'][:n].astype(str)) and np.array_equal(fam, syn['family'][:n])
    assert np.array_equal(k, syn['kerr'][n:]) and syn['off'].size == 2 * n + 1
    child_off = np.r_[0, np.cumsum(child['len'])].astype(np.int64)
    # historical Step 530 'full' design: both sides re-processed by A.prefixes with e = n - 1
    pc, rc = A.prefixes(items_c, bench)
    pw, rw = A.prefixes(items_w, bench)
    h_raw, h_act = np.r_[rc, rw], np.r_[pc.act, pw.act]
    h_off = np.r_[0, np.cumsum(np.r_[n_real[pj], child['len']])].astype(np.int64)
    h_gap = L.gap_flags(L.r0_cols(h_raw, h_act, h_off) @ z['weights1'], h_off)
    h_sg = heads.rg0(h_raw, h_act) @ z['weights2']
    sub = np.array([u.rsplit('-', 1)[0] for u in real.uids[pj]]) if bench == 'processbench' else np.full(n, 'prmbench')
    if bench == 'processbench':
        assert np.array_equal(sub, real.sub[pj])
    return dict(n_pairs=n, fam=fam, k=k, pj=pj, cj=np.array(meta['cj']), child_uid=np.array(meta['child_uid']),
                parent_uid=real.uids[pj], group=real.group[pj], sub=sub, n_steps=n_real[pj],
                child_off=child_off, child_gap=np.concatenate(child['gap']),
                child_original=np.concatenate(child['original']), child_corrected=np.concatenate(child['corrected']),
                hist_off=h_off, hist_gap=h_gap, hist_original=h_sg)


def pairs_ns(P):
    return SimpleNamespace(n=int(P['n_pairs']), fam=P['fam'].astype(str), k=P['k'], pj=P['pj'],
                           parent=P['parent_uid'].astype(str), group=P['group'], sub=P['sub'].astype(str),
                           n_steps=P['n_steps'], child_off=P['child_off'], child_gap=P['child_gap'].astype(bool),
                           child_score=dict(original=P['child_original'], corrected=P['child_corrected']))


def full_layout(real, pairs, score):
    """A.calibrate layout: answers 0..n-1 = pseudo-clean (the parents' real rows), n..2n-1 = pseudo-wrong (children)."""
    n, pj = pairs.n, pairs.pj
    rows = np.concatenate([np.arange(real.off[p], real.off[p + 1]) for p in pj])
    gap = np.r_[real.gap[rows], pairs.child_gap]
    s = np.r_[real.score[score][rows], pairs.child_score[score]]
    lens = np.r_[np.diff(real.off)[pj], np.diff(pairs.child_off)]
    p = dict(n_pairs=n, off=np.r_[0, np.cumsum(lens)].astype(np.int64), kerr=np.r_[np.full(n, -1), pairs.k],
             sub=np.r_[pairs.sub, pairs.sub], parent=np.r_[pairs.parent, pairs.parent])
    return p, gap, s


def pseudo_metric_b(bench, flags, p):
    """PRMBench pseudo-metric, convention b: as A.pseudo_metric, but child steps after k are not scored."""
    assert bench == 'prmbench'
    n = p['n_pairs']; off = p['off']
    err = np.zeros(len(flags), bool); keep = np.ones(len(flags), bool)
    wr = np.arange(n, 2 * n)
    err[off[wr] + p['kerr'][wr]] = True
    for j in wr:
        keep[off[j] + p['kerr'][j] + 1:off[j + 1]] = False
    return L.prmscore(err, flags, keep, off)


def calibrate_ref(bench, gap, s2, p, conv='a'):
    """A.calibrate (conv a) or the same procedure with pseudo_metric_b (conv b). Reference implementation."""
    if conv == 'a' or bench == 'processbench':
        return A.calibrate(bench, gap, s2, p)
    nc = p['off'][p['n_pairs']]
    ref = s2[:nc][gap[:nc]]
    taus = np.array([-np.inf if b >= 1 else ref.max() if b <= 0 else np.quantile(ref, 1 - b) for b in GRID])
    curve = np.array([pseudo_metric_b(bench, gap & (s2 > t), p) for t in taus])
    chosen = np.flatnonzero(curve >= curve.max() - 1e-12)[-1]
    return dict(beta=float(GRID[chosen]), tau=float(taus[chosen]), synthetic_metric=float(curve[chosen]))


# ===================================================================================================== calibration
class FullCal:
    """Vectorized rule-C calibration on full-answer pairs. calibrate(m) for an integer pair-multiplicity vector m
    equals calibrate_ref on the pairs repeated m times (Phase.slice_pairs layout); gate in gates.py."""

    def __init__(self, bench, real, pairs, score, conv='a'):
        self.bench, self.n, self.conv = bench, pairs.n, conv
        n, k, pj = pairs.n, pairs.k, pairs.pj
        s_r, g_r, off_r = real.score[score], real.gap, real.off
        s_c, g_c, off_c = pairs.child_score[score], pairs.child_gap, pairs.child_off
        self.pj, self.nreal = pj, real.n
        self.mc = seg_max(s_r, g_r, off_r)[pj]                           # clean host opened  <=>  mc > tau
        rk = off_c[:-1] + k
        self.hk = np.where(g_c[rk], s_c[rk], -np.inf)                    # flag at k  <=>  hk > tau
        pos = np.arange(off_c[-1]) - np.repeat(off_c[:-1], np.diff(off_c))
        kk = np.repeat(k, np.diff(off_c))
        own_c = np.repeat(np.arange(n), np.diff(off_c))
        self.mb = seg_max(s_c, g_c & (pos < kk), off_c)                  # no flag before k  <=>  mb <= tau
        own_r = np.repeat(np.arange(real.n), np.diff(off_r))
        self.ref_v, self.ref_own = s_r[g_r], own_r[g_r]                  # GAP-flagged steps of the real hosts
        if bench == 'processbench':
            self.subidx = np.array([SUBSETS.index(x) for x in pairs.sub])
        else:
            keep_c = (pos != kk) if conv == 'a' else (pos < kk)          # conv a: every child step but k is valid
            fc = g_c & keep_c
            vals = np.r_[self.ref_v, s_c[fc]]
            self.v_order = np.argsort(vals, kind='stable')
            self.v_sorted = vals[self.v_order]
            is_real = np.r_[np.ones(len(self.ref_v), bool), np.zeros(int(fc.sum()), bool)][self.v_order]
            owner = np.r_[self.ref_own, own_c[fc]][self.v_order]
            self.v_real_pos, self.v_real_own = np.flatnonzero(is_real), owner[is_real]       # weight = host multiplicity
            self.v_child_pos, self.v_child_own = np.flatnonzero(~is_real), owner[~is_real]   # weight = pair multiplicity
            lens_r, lens_c = np.diff(off_r)[pj], np.diff(off_c)
            self.nvalid = lens_r + (lens_c - 1 if conv == 'a' else k)
            self.hk_order = np.argsort(self.hk, kind='stable')
            self.hk_sorted = self.hk[self.hk_order]

    def host_mult(self, m):
        return np.bincount(self.pj, weights=m, minlength=self.nreal).astype(np.int64)

    def taus(self, m):
        ref = np.repeat(self.ref_v, self.host_mult(m)[self.ref_own])
        assert len(ref) > 0 and np.isfinite(ref).all()
        t = np.empty(len(GRID))
        t[0] = ref.max(); t[-1] = -np.inf
        t[1:-1] = np.quantile(ref, 1 - GRID[1:-1])
        return t, len(ref)

    def curve(self, m, t):
        if self.bench == 'processbench':
            T = t[None, :]
            hit = ((self.hk[:, None] > T) & (self.mb[:, None] <= T)).astype(np.float64)
            ok = (self.mc[:, None] <= T).astype(np.float64)
            f1 = []
            for j in range(4):
                w = np.where(self.subidx == j, m, 0).astype(np.float64)
                ne = w.sum()
                assert ne > 0, f'subset {SUBSETS[j]} has no pair'
                ea = 100 * ((w @ hit) / ne)
                ca = 100 * ((w @ ok) / ne)
                f1.append(np.where(ea + ca > 0, 2 * ea * ca / np.where(ea + ca > 0, ea + ca, 1.), 0.))
            return np.mean(np.vstack(f1), axis=0)
        mh = self.host_mult(m)
        wv = np.empty(len(self.v_sorted), np.float64)
        wv[self.v_real_pos] = mh[self.v_real_own]
        wv[self.v_child_pos] = m[self.v_child_own]
        cv = np.r_[0., np.cumsum(wv)]
        fn = cv[-1] - cv[np.searchsorted(self.v_sorted, t, side='right')]
        wk = m[self.hk_order].astype(np.float64)
        ck = np.r_[0., np.cumsum(wk)]
        tn = ck[-1] - ck[np.searchsorted(self.hk_sorted, t, side='right')]
        E = float(m.sum())                                               # one error step (k) per pseudo-wrong answer
        V = float(m.astype(np.float64) @ self.nvalid.astype(np.float64))
        tp, fp = V - fn, E - tn
        d1 = 2 * tp + fp + fn; d2 = 2 * tn + fp + fn
        f1p = np.divide(2 * tp, d1, out=np.zeros_like(tp), where=d1 > 0)
        f1n = np.divide(2 * tn, d2, out=np.zeros_like(tn), where=d2 > 0)
        return 50 * (f1p + f1n)

    def calibrate(self, m):
        m = np.asarray(m, np.int64)
        t, nref = self.taus(m)
        c = self.curve(m, t)
        assert np.isfinite(c).all()
        j = np.flatnonzero(c >= c.max() - 1e-12)[-1]
        return dict(beta=float(GRID[j]), tau=float(t[j]), synthetic_metric=float(c[j]), n_reference_steps=int(nref))

    def mult(self, ids):
        m = np.zeros(self.n, np.int64)
        np.add.at(m, np.asarray(ids), 1)
        return m

    def single(self, ids):
        return self.calibrate(self.mult(ids))

    def bootmed(self, ids, parent, draws=RECAL_DRAWS):
        """G.recalibrated_tau on the pairs `ids`: median over parent-bootstrap draws (fresh rng, seed 20261118)."""
        ids = np.asarray(ids)
        unique, inverse = np.unique(parent[ids], return_inverse=True)
        rng = np.random.default_rng(BOOT_SEED)
        taus = []
        for _ in range(draws):
            cnt = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
            m = np.zeros(self.n, np.int64); m[ids] = cnt[inverse]
            taus.append(self.calibrate(m)['tau'])
        taus = np.array(taus)
        return dict(tau=float(np.median(taus)), p05=float(np.quantile(taus, .05)), p95=float(np.quantile(taus, .95)))


def prefix_pseudo(bench, real):
    """Label-free prefix pairs of SynCal (the incumbent design), in X.PseudoCal's namespace (copy of the pseudo part
    of X.load_bench, without its label reads)."""
    rul = npz(X.RULES / f'RULES_{bench}.npz')
    pre = npz(X.DEC1 / f'{bench}_PREDICTIONS.npz')
    syn = npz(X.SYN / f'{bench}_SYNTHETIC.npz')
    assert np.array_equal(rul['uids'].astype(str), real.uids) and np.array_equal(rul['flagsC'], real.frozen['original'])
    for key in ('kerr', 'parent', 'family'):
        assert np.array_equal(syn[key], rul[f'pseudo_{key}']) and np.array_equal(pre[f'pseudo_{key}'], rul[f'pseudo_{key}'])
    kerr = rul['pseudo_kerr']; n = len(kerr) // 2
    pos = {u: j for j, u in enumerate(real.uids)}
    return SimpleNamespace(bench=bench, n=n, off=syn['off'], kerr=kerr, k=kerr[n:], sub=syn['sub'],
                           family=rul['pseudo_family'][:n].astype(str), parent=rul['pseudo_parent'][:n].astype(str),
                           pj=np.array([pos[u] for u in rul['pseudo_parent'][:n].astype(str)]),
                           gap=rul['pseudo_flags'].astype(bool), keepB=rul['pseudo_keepB'][:n].astype(bool),
                           score=dict(original=rul['pseudo_sg'], corrected=pre['step_position_pseudo_global']),
                           known=dict(syn, n_pairs=n))


def length_strata(pairs):
    """Matched-random strata (label-free, fixed in PROTOCOL.md): family | PB subset | answer-length quintile."""
    edges = np.quantile(pairs.n_steps, [.2, .4, .6, .8])
    q = np.searchsorted(edges, pairs.n_steps, side='left')
    sub = pairs.sub if pairs.sub[0] != 'prmbench' else np.full(pairs.n, '')
    return np.array([f'{f}|{s}|{int(b)}' for f, s, b in zip(pairs.fam, sub, q)]), edges


def folds(real):
    return X.folds(real, real.bench)


def save_json(path, value):
    Path(path).write_text(json.dumps(jsonable(rnd(value, 10)), indent=1) + '\n')
