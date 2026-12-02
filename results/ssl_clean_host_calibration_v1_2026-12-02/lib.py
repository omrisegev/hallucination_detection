"""Shared code for the clean-host calibration study (PROTOCOL.md). Dev side only.

Archived functions are loaded read-only from their own files (as stage2.py / the red team did): A.calibrate,
L.pb_metrics / L.prmscore / L.pb_predict, RA.score_flags / RA.diff_ci, Pos.Boot. The vectorized versions below must
reproduce them exactly (gate in run.py). Run with `.venv/bin/python -B` so no bytecode is written next to them.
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
ROOT = HERE.parent.parent
RES = ROOT / 'results'
EXP = RES / 'ssl_corrected_global_score_v1_2026-12-01'
DEC1 = RES / 'ssl_position_recalibration_dev_v1_2026-12-01'
RULES = RES / 'ssl_step_threshold_v1' / 'dev_rule_agentS2' / 'out'
SYN = RES / 'ssl_drop_energy_js_dev_v1_2026-11-26'
REPLAY = RES / 'ssl_feature_diagnostics_v1_2026-11-26' / 'replay'
BENCHES = ('processbench', 'prmbench')
SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')
GRID = np.round(np.arange(0, 1.0001, .01), 2)
BOOT_SEED, BOOT_DRAWS, RECAL_DRAWS = 20261118, 2000, 200
STUDY_SEED = 20261202
TAU_ORIG = {'processbench': 1.4023637527655426, 'prmbench': 2.035306788637433}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G = load('corrected_global_run', EXP / 'run.py')          # gives the archived A, L, RA, Pos, Phase modules
A, L, RA, Pos, Phase = G.A, G.L, G.RA, G.Pos, G.Phase
FREEZE = json.loads((EXP / 'FREEZE.json').read_text())
TAU_CORR = {b: FREEZE['benchmarks'][b]['recalibration']['tau'] for b in BENCHES}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ independent checks (verbatim red-team copies)
def pb_f1_indep(pred, lab, sub):
    """Copy of redteam_C/rt_common.pb_f1_indep."""
    f = []
    for s in SUBSETS:
        e = (sub == s) & (lab >= 0)
        c = (sub == s) & (lab < 0)
        ea = 100.0 * np.mean(pred[e] == lab[e])
        ca = 100.0 * np.mean(pred[c] == -1)
        f.append(0.0 if ea + ca == 0 else 2 * ea * ca / (ea + ca))
    return float(np.mean(f))


def prmscore_indep(err, flags, keep):
    """Copy of redteam_C/rt_common.prmscore_indep."""
    y = ~err[keep]
    p = ~flags[keep]
    tp = np.sum(y & p); fp = np.sum(~y & p); tn = np.sum(~y & ~p); fn = np.sum(y & ~p)
    f1p = 2 * tp / (2 * tp + fp + fn)
    f1n = 2 * tn / (2 * tn + fp + fn)
    return float(50 * (f1p + f1n))


def first_flag(flags, off):
    pred = np.full(len(off) - 1, -1)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        idx = np.flatnonzero(flags[a:b])
        if idx.size:
            pred[j] = idx[0]
    return pred


# ------------------------------------------------------------------ data
def seg_max(values, mask, off):
    """Per answer max of values over mask (-inf if none)."""
    v = np.where(mask, values, -np.inf)
    out = np.full(len(off) - 1, -np.inf)
    nz = np.diff(off) > 0
    out[nz] = np.maximum.reduceat(v, off[:-1][nz])
    return out


def load_bench(bench):
    """Real dev arrays (labels from the Stage 1 replay file, dev only) and the pseudo pairs for both scores."""
    rep = npz(REPLAY / f'{bench}_dev.npz')
    fro = npz(EXP / f'FROZEN_{bench}_dev.npz')
    rul = npz(RULES / f'RULES_{bench}.npz')
    pre = npz(DEC1 / f'{bench}_PREDICTIONS.npz')
    syn = npz(SYN / f'{bench}_SYNTHETIC.npz')
    assert np.array_equal(rep['uids'], fro['uids']) and np.array_equal(rep['off'], fro['off'])
    assert np.array_equal(rep['flags_gap'], fro['gap']) and np.array_equal(rep['flags_final'], fro['syncal_frozen'])
    assert np.array_equal(rul['uids'], rep['uids']) and np.array_equal(rul['flagsC'], fro['syncal_frozen'])
    for key in ('kerr', 'parent', 'family'):
        assert np.array_equal(syn[key], rul[f'pseudo_{key}']) and np.array_equal(pre[f'pseudo_{key}'], rul[f'pseudo_{key}'])
    assert np.array_equal(np.diff(syn['off']), rul['pseudo_len']) and np.array_equal(pre['pseudo_off'], syn['off'])
    off = rep['off']
    real = SimpleNamespace(bench=bench, uids=rep['uids'], off=off, n=len(off) - 1, group=rep['group'], sub=rep['sub'],
                           lab=rep['lab'], err=rep['err'].astype(bool), keep=rep['keep'].astype(bool),
                           gap=fro['gap'].astype(bool),
                           score=dict(original=fro['score_original'], corrected=fro['score_corrected']),
                           frozen=dict(original=fro['syncal_frozen'].astype(bool),
                                       corrected=fro['corrected_global_recalibrated'].astype(bool)))
    kerr = rul['pseudo_kerr']; n = len(kerr) // 2
    assert (kerr[:n] == -1).all() and (kerr[n:] >= 1).all()
    assert np.array_equal(rul['pseudo_parent'][:n], rul['pseudo_parent'][n:])
    pos = {u: j for j, u in enumerate(real.uids)}
    pseudo = SimpleNamespace(n=n, off=syn['off'], kerr=kerr, k=kerr[n:], sub=syn['sub'], family=rul['pseudo_family'][:n],
                             parent=rul['pseudo_parent'][:n], pj=np.array([pos[u] for u in rul['pseudo_parent'][:n]]),
                             gap=rul['pseudo_flags'].astype(bool), keepB=rul['pseudo_keepB'][:n].astype(bool),
                             score=dict(original=rul['pseudo_sg'], corrected=pre['step_position_pseudo_global']))
    assert np.array_equal(pseudo.sub[:n], pseudo.sub[n:])
    return real, pseudo


# ------------------------------------------------------------------ vectorized pseudo-benchmark calibration
class PseudoCal:
    """Precomputes per-pair scalars so calibrate(m) for a pair multiplicity vector m equals
    A.calibrate on the pairs repeated m times (Phase.slice_pairs layout)."""

    def __init__(self, bench, pseudo, score):
        self.bench, n, off, gap, s = bench, pseudo.n, pseudo.off, pseudo.gap, score
        self.n = n
        k = pseudo.k
        cl = np.arange(n); wr = np.arange(n, 2 * n)
        self.mc = seg_max(s, gap, off)[cl]                               # clean: no flag  <=>  mc <= tau
        last = off[wr] + k                                               # the corrupted step (local k = last step)
        assert np.array_equal(last, off[wr + 1] - 1)
        self.hk = np.where(gap[last], s[last], -np.inf)                  # flag at k  <=>  hk > tau
        before = np.ones(off[-1], bool); before[last] = False
        self.mb = seg_max(s, gap & before, off)[wr]                      # no flag before k  <=>  mb <= tau
        rows_c = np.arange(off[n]); own_c = np.repeat(cl, np.diff(off)[:n])
        fc = gap[rows_c]
        self.ref_v, self.ref_own = s[rows_c][fc], own_c[fc]              # GAP-flagged pseudo-clean steps
        if bench == 'processbench':
            self.subidx = np.array([SUBSETS.index(x) for x in pseudo.sub[:n]])
        else:                                                            # valid steps = clean 0..k and wrong 0..k-1
            rows_w = np.arange(off[n], off[-1]); own_w = np.repeat(cl, np.diff(off)[n:])
            fw = gap[rows_w] & before[rows_w]
            self.val_v = np.r_[s[rows_c][fc], s[rows_w][fw]]
            self.val_own = np.r_[own_c[fc], own_w[fw]]
            self.nvalid = 2 * k + 1

    def taus(self, m):
        ref = np.repeat(self.ref_v, m[self.ref_own])
        assert len(ref) > 0 and np.isfinite(ref).all()
        t = np.empty(len(GRID))
        t[0] = ref.max(); t[-1] = -np.inf
        t[1:-1] = np.quantile(ref, 1 - GRID[1:-1])
        return t, len(ref)

    def curve(self, m, t):
        T = t[None, :]
        if self.bench == 'processbench':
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
        tn = m.astype(np.float64) @ (self.hk[:, None] > T).astype(np.float64)
        E = float(m.sum()); V = float(m.astype(np.float64) @ self.nvalid.astype(np.float64))
        vals = np.sort(np.repeat(self.val_v, m[self.val_own]))
        fn = (len(vals) - np.searchsorted(vals, t, side='right')).astype(float)
        tp, fp = V - fn, E - tn
        d1 = 2 * tp + fp + fn; d2 = 2 * tn + fp + fn
        f1p = np.divide(2 * tp, d1, out=np.zeros_like(tp), where=d1 > 0)
        f1n = np.divide(2 * tn, d2, out=np.zeros_like(tn), where=d2 > 0)
        return 50 * (f1p + f1n)

    def calibrate(self, m):
        t, nref = self.taus(m)
        c = self.curve(m, t)
        assert np.isfinite(c).all()
        j = np.flatnonzero(c >= c.max() - 1e-12)[-1]
        return dict(beta=float(GRID[j]), tau=float(t[j]), synthetic_metric=float(c[j]), n_reference_steps=int(nref))

    def mult(self, ids):
        m = np.zeros(self.n, np.int64)
        np.add.at(m, ids, 1)
        return m

    def single(self, ids):
        return self.calibrate(self.mult(ids))

    def bootmed(self, ids, parent, draws=RECAL_DRAWS):
        """Dec 2 recalibrated_tau on the pairs `ids`: median over parent-bootstrap draws (fresh rng, seed 20261118)."""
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


# ------------------------------------------------------------------ vectorized real-dev metric over many taus
class RealEval:
    def __init__(self, real, score, answers=None):
        self.real, self.s = real, score
        off, gap, lab = real.off, real.gap, real.lab
        self.M = seg_max(score, gap, off)                                # opened  <=>  M > tau
        if real.bench == 'processbench':
            e = lab >= 0
            row = off[:-1] + np.where(e, lab, 0)
            self.HK = np.where(e & gap[row], score[row], -np.inf)
            pos = np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off))
            before = pos < np.repeat(np.where(e, lab, 0), np.diff(off))
            self.MB = seg_max(score, gap & before, off)
            self.e = e
            self.subidx = np.array([SUBSETS.index(x) for x in real.sub])
        self.set_answers(answers)

    def set_answers(self, answers):
        """Restrict the metric to a subset of answers (used by the cross-fitted ceiling)."""
        real = self.real
        a = np.ones(real.n, bool) if answers is None else answers
        self.a = a
        if real.bench == 'prmbench':
            st = np.repeat(a, np.diff(real.off))
            kk = real.keep & st
            self.Vk = float((~real.err & kk).sum()); self.Ek = float((real.err & kk).sum())
            self.val = np.sort(self.s[~real.err & kk & real.gap]); self.erv = np.sort(self.s[real.err & kk & real.gap])

    def metric(self, t):
        t = np.atleast_1d(np.asarray(t, float)); T = t[None, :]
        if self.real.bench == 'processbench':
            hit = (self.HK[:, None] > T) & (self.MB[:, None] <= T)
            ok = self.M[:, None] <= T
            f1 = []
            for j in range(4):
                e = (self.subidx == j) & self.e & self.a; c = (self.subidx == j) & ~self.e & self.a
                ea = 100 * (hit[e].sum(0) / e.sum()); ca = 100 * (ok[c].sum(0) / c.sum())
                f1.append(np.where(ea + ca > 0, 2 * ea * ca / np.where(ea + ca > 0, ea + ca, 1.), 0.))
            return np.mean(np.vstack(f1), axis=0)
        fn = (len(self.val) - np.searchsorted(self.val, t, side='right')).astype(float)
        tn = (len(self.erv) - np.searchsorted(self.erv, t, side='right')).astype(float)
        tp, fp = self.Vk - fn, self.Ek - tn
        d1 = 2 * tp + fp + fn; d2 = 2 * tn + fp + fn
        f1p = np.divide(2 * tp, d1, out=np.zeros_like(tp), where=d1 > 0)
        f1n = np.divide(2 * tn, d2, out=np.zeros_like(tn), where=d2 > 0)
        return 50 * (f1p + f1n)

    def candidates(self):
        v = np.unique(self.s[self.real.gap & np.repeat(self.a, np.diff(self.real.off))])
        return np.r_[-np.inf, v]

    def best(self):
        """Exact label-optimal tau over the answers in self.a: max over all distinct flag sets; the first maximizing
        plateau [lo, hi) and its midpoint."""
        cand = self.candidates(); cv = self.metric(cand)
        idx = np.flatnonzero(cv >= cv.max() - 1e-12)
        members = set(idx.tolist())
        j0 = j1 = int(idx[0])
        while j1 + 1 < len(cand) and (j1 + 1) in members:
            j1 += 1
        lo = cand[j0]; hi = cand[j1 + 1] if j1 + 1 < len(cand) else cand[j1] + 1.
        mid = (lo + hi) / 2 if np.isfinite(lo) else hi - 1.
        return dict(value=float(cv[j0]), tau_lo=float(lo), tau_hi=float(hi), tau_mid=float(mid),
                    n_candidates=int(len(cand)), n_maximizers=int(len(idx)))


# ------------------------------------------------------------------ folds and scoring
def folds(real, bench):
    """2 folds of question groups; groups sorted by sha256 within strata of joined PB subsets, alternately assigned."""
    strata = {}
    for g in np.unique(real.group):
        st = '+'.join(sorted(set(real.sub[real.group == g]))) if bench == 'processbench' else 'all'
        strata.setdefault(st, []).append(str(g))
    fold = {}
    for st, groups in strata.items():
        groups.sort(key=lambda g: hashlib.sha256(f'{STUDY_SEED}|{bench}|{g}'.encode()).hexdigest())
        for i, g in enumerate(groups):
            fold[g] = i % 2
    return np.array([fold[str(g)] for g in real.group])


def labels_ns(real):
    return SimpleNamespace(bench=real.bench, off=real.off, lab=real.lab, sub=real.sub, err=real.err, keep=real.keep)


def summary(real, flags, boot):
    """Archived scorer (RA.score_flags with the group bootstrap) plus counts; independent metric check."""
    data = labels_ns(real)
    pred = L.pb_predict(flags, real.off)
    sc = RA.score_flags(data, flags, boot.W, boot.gi, pred if real.bench == 'processbench' else None)
    opened = np.add.reduceat(flags.astype(int), real.off[:-1]) > 0
    out = dict(opened=int(opened.sum()), opened_share=float(opened.mean()))
    if real.bench == 'processbench':
        e = real.lab >= 0
        out.update(F1=float(sc['F1']), exact=int((e & (pred == real.lab)).sum()), clean=int((~e & (pred < 0)).sum()),
                   err_acc=float(sc['err_acc']), clean_acc=float(sc['clean_acc']),
                   opened_clean=int((~e & opened).sum()), opened_error=int((e & opened).sum()))
        assert abs(pb_f1_indep(pred, real.lab, real.sub) - out['F1']) < 1e-9
    else:
        k = real.keep
        out.update(PRMScore=float(sc['PRMScore']), flagged_steps=int(flags.sum()),
                   flagged_error_steps_kept=int((flags & real.err & k).sum()),
                   flagged_valid_steps_kept=int((flags & ~real.err & k).sum()),
                   TPR_err=float(sc['TPR_err']), FPR_err=float(sc['FPR_err']))
        assert abs(prmscore_indep(real.err, flags, real.keep) - out['PRMScore']) < 1e-9
    return out, sc


def metric_name(bench):
    return 'F1' if bench == 'processbench' else 'PRMScore'


def rnd(x, k=4):
    if isinstance(x, dict):
        return {str(a): rnd(b, k) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    if isinstance(x, np.ndarray):
        return rnd(x.tolist(), k)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if not np.isfinite(x) else round(x, k)
    return x


def jsonable(x):
    if isinstance(x, dict):
        return {str(a): jsonable(b) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, float) and np.isnan(x):
        return 'NaN'
    if isinstance(x, float) and not np.isfinite(x):
        return '-Infinity' if x < 0 else 'Infinity'
    return x
