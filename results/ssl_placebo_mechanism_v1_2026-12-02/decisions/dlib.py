"""Shared helpers for the decisions-level study of the placebo puzzle (DEV SIDE ONLY).

Reads only dev arrays: the replay dev npz (raw telemetry, SynCal heads, dev labels) and FROZEN_*_dev.npz.
Labels come from the replay dev npz; STAGE2_DEV_CHECK.json (status PASS) shows they equal the archived loader's
dev slice, so the full-pool loader (which also holds test labels) is never called here.
The only test-side quantity used is the test STEP COUNT constant in run.py (G.TEST_SIZES), to advance the noise RNG
exactly as redteam_C/part2_placebo.py did; no test array, metric or label is read.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

RC = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
          '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/redteam_C')
TMP = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
           '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/decisions_agent')
sys.path.insert(0, str(RC))
import rt_common as C  # noqa: E402  (loads run.py as module G; reads no data at import)

G, Pos, L, D, R, RA = C.G, C.Pos, C.L, C.D, C.R, C.RA
Phase = R.Phase
BUNDLE = C.ROOT / 'local_cache' / 'rz_bundle_a424b15d'
COLS = Pos.COLS                                    # chosen_surprisal 2, realized_z 11, realized_drv 12
SHORT = dict(chosen_surprisal='cs', realized_z='rz', realized_drv='rd')
SUBSETS = C.SUBSETS
SEED, DRAWS = 20261118, 2000
TEST_STEPS = {b: int(G.TEST_SIZES[b][1]) for b in G.TEST_SIZES}   # RNG bookkeeping only


# ---------------------------------------------------------------- data
def load_dev(bench):
    with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    fz = C.frozen(bench, 'dev')
    assert np.array_equal(fz['uids'], d['uids']) and np.array_equal(fz['off'], d['off'])
    assert np.array_equal(fz['gap'].astype(bool), d['flags_gap'].astype(bool))
    assert np.array_equal(fz['syncal_frozen'].astype(bool), d['flags_final'].astype(bool))
    assert np.abs(fz['score_original'] - d['score2']).max() < 1e-9
    off = d['off']
    n = np.diff(off)
    pos = np.arange(off[-1]) - np.repeat(off[:-1], n)
    data = SimpleNamespace(bench=bench, off=off, lab=d['lab'], sub=d['sub'], err=d['err'].astype(bool),
                           keep=d['keep'].astype(bool))
    B = SimpleNamespace(bench=bench, d=d, fz=fz, data=data, off=off, n=n, pos=pos,
                        aid=np.repeat(np.arange(len(n)), n), raw=d['raw'], act=d['act'].astype(bool),
                        gap=d['flags_gap'].astype(bool), syn=d['flags_final'].astype(bool),
                        s_syn=d['score2'].astype(float), x2_syn=d['head2_input'], w_syn=d['weights2'].astype(float),
                        group=d['group'], names=[str(x) for x in d['names']])
    # answer-length quintile bins (dev, label-free); integer ties make them unequal (PB edges 5, 6, 7, 10)
    edges = [int(e) for e in np.unique(np.quantile(n, [.2, .4, .6, .8]))]
    B.len_edges = edges
    B.lenbin = np.digitize(n, edges)
    lo = [int(n.min())] + edges
    hi = [e - 1 for e in edges] + [int(n.max())]
    B.len_names = [f'{a}' if a == b else (f'{a}+' if k == len(edges) else f'{a}-{b}') for k, (a, b) in enumerate(zip(lo, hi))]
    np.testing.assert_allclose(B.x2_syn @ B.w_syn, B.s_syn, atol=1e-12, rtol=0)
    B.pool = SimpleNamespace(off=off, pos=pos)
    return B


def reproduce_syncal(B):
    """SynCal from raw: head 1 L-SML on R0 -> GAP; head 2 L-SML on dev RankGauss; fixed tau (run.py TAU)."""
    s1, _, _ = L.lsml_linear(L.r0_cols(B.raw, B.act, B.off))
    s2, _, _ = L.lsml_linear(L.RankGauss(B.raw, B.act)(B.raw, B.act))
    if np.corrcoef(s2, s1)[0, 1] < 0:
        s2 = -s2
    gap = L.gap_flags(s1, B.off)
    flags = gap & (s2 > G.TAU[B.bench])
    assert np.array_equal(gap, B.gap), 'GAP not reproduced'
    np.testing.assert_allclose(s2, B.s_syn, atol=1e-9, rtol=0)
    assert np.array_equal(flags, B.syn), 'SynCal flags not reproduced'
    return flags


# ---------------------------------------------------------------- arms
def fit_head2(matrix, act, off):
    """Mirror of run.py fit_maps(matrix, act, off, 'lsml'), keeping the RankGauss values and L-SML meta."""
    rg = L.RankGauss(matrix, act)
    x2 = rg(matrix, act)
    (s1, s2), (w1, w2), (m1, m2) = Phase.fit_maps(L.r0_cols(matrix, act, off), x2, 'lsml')
    w2 = np.asarray(w2, float)
    s2 = np.asarray(s2, float)
    assert np.abs(x2 @ w2 - s2).max() <= 1e-7 * max(1.0, np.abs(s2).max())
    return SimpleNamespace(x2=x2, w2=w2, s=s2, K=int(m2['K']), groups=m2['groups'])


def noise_raw(B, seed):
    """Exactly part2_placebo's dev noise: per column (2, 11, 12) one dev draw, then one test-sized draw (discarded)."""
    nr = np.random.default_rng(1000 + seed)
    raw = B.raw.copy()
    for j in COLS.values():
        raw[:, j] = nr.standard_normal(len(raw))
        nr.standard_normal(TEST_STEPS[B.bench])
    return raw


def matched(B, s):
    k = G.syncal_count(B.bench, B.syn, B.off)
    tau, flags, info = G.transfer(B.bench, B.gap, s, k, B.off)
    return tau, flags, info


def strat_flags(B, s, strata):
    """Count matched to SynCal inside each stratum (answers for PB, flagged steps for PRMB); same midpoint rule."""
    tau_step = np.empty(len(s))
    if B.bench == 'processbench':
        vals = G.answer_max(B.gap, s, B.off)
        opened = G.counts(B.syn, B.off) > 0
        for q in np.unique(strata):
            m = strata == q
            v = np.sort(vals[m])[::-1]
            kq = int(opened[m].sum())
            t = v[0] + 1 if kq == 0 else (v[-1] - 1 if kq == len(v) else (v[kq - 1] + v[kq]) / 2)
            tau_step[np.repeat(m, B.n)] = t
    else:
        sq = np.repeat(strata, B.n)
        for q in np.unique(strata):
            m = sq == q
            v = np.sort(s[m & B.gap])[::-1]
            kq = int((B.syn & m).sum())
            t = v[0] + 1 if kq == 0 else (v[-1] - 1 if kq == len(v) else (v[kq - 1] + v[kq]) / 2)
            tau_step[m] = t
    return B.gap & (s > tau_step)


# ---------------------------------------------------------------- scoring
class Scorer:
    def __init__(self, B):
        self.B = B
        self.boot = Pos.Boot(B.group, draws=DRAWS, seed=SEED)
        self.metric = 'F1' if B.bench == 'processbench' else 'PRMScore'
        self.syn = self.score(flags=B.syn)

    def score(self, flags=None, pred=None):
        B = self.B
        if B.bench == 'processbench' and pred is None:
            pred = L.pb_predict(flags, B.off)
        sc = RA.score_flags(B.data, flags, self.boot.W, self.boot.gi, pred)
        if B.bench == 'processbench':
            assert abs(sc['F1'] - C.pb_f1_indep(pred, B.data.lab, B.data.sub)) < 1e-9
        else:
            assert abs(sc['PRMScore'] - C.prmscore_indep(B.data.err, flags, B.data.keep)) < 1e-9
        return sc

    def vs_syn(self, sc):
        d = RA.diff_ci(sc, self.syn, self.metric)
        draws = (sc['_boot'][self.metric] - self.syn['_boot'][self.metric])[1:]
        d['share_le_0'] = float(np.mean(draws <= 0))
        return d

    def diff(self, a, b):
        return RA.diff_ci(a, b, self.metric)


def hm(e, c):
    return 0.0 if e + c == 0 else 2 * e * c / (e + c)


def pb_state(pred, lab):
    """Erroneous-answer state: closed / hit / early (flag before gold) / late (flag after gold)."""
    return np.where(pred < 0, 'closed', np.where(pred == lab, 'hit', np.where(pred < lab, 'early', 'late')))


def decompose(B, pred0, pred1):
    """Exact split of PB F1(pred1) - F1(pred0) into per-answer contributions.
    Per subset: Shapley split of the harmonic-mean change into error-accuracy and clean-accuracy parts; each part is
    spread equally over the answers that changed it (rescued +, lost -, clean newly unflagged +, newly flagged -).
    (a) = answers whose opened/closed status changed; (b) = answers opened in both arms (first flag moved)."""
    lab, sub = B.data.lab, B.data.sub
    err = lab >= 0
    o0, o1 = pred0 >= 0, pred1 >= 0
    h0, h1 = err & (pred0 == lab), err & (pred1 == lab)
    rescued, lost = h1 & ~h0, h0 & ~h1
    unflag, newflag = ~err & o0 & ~o1, ~err & ~o0 & o1
    status = o0 != o1
    both = o0 & o1
    contrib = np.zeros(len(lab))
    per_sub, total = {}, 0.0
    for s in SUBSETS:
        e, c = (sub == s) & err, (sub == s) & ~err
        ne, nc = int(e.sum()), int(c.sum())
        ea0, ea1 = 100 * h0[e].mean(), 100 * h1[e].mean()
        ca0, ca1 = 100 * (~o0[c]).mean(), 100 * (~o1[c]).mean()
        e_part = .5 * ((hm(ea1, ca0) - hm(ea0, ca0)) + (hm(ea1, ca1) - hm(ea0, ca1)))
        c_part = .5 * ((hm(ea0, ca1) - hm(ea0, ca0)) + (hm(ea1, ca1) - hm(ea1, ca0)))
        net_e = int(rescued[e].sum() - lost[e].sum())
        net_c = int(unflag[c].sum() - newflag[c].sum())
        em, cm = (ea0 + ea1) / 2, (ca0 + ca1) / 2
        u = e_part / net_e if net_e else 2 * cm ** 2 / (em + cm) ** 2 * 100 / ne
        v = c_part / net_c if net_c else 2 * em ** 2 / (em + cm) ** 2 * 100 / nc
        contrib[e & rescued] += u / 4
        contrib[e & lost] -= u / 4
        contrib[c & unflag] += v / 4
        contrib[c & newflag] -= v / 4
        d_s = hm(ea1, ca1) - hm(ea0, ca0)
        total += d_s / 4
        per_sub[s] = dict(n_error=ne, n_clean=nc, err_acc=[ea0, ea1], clean_acc=[ca0, ca1], F1=[hm(ea0, ca0), hm(ea1, ca1)],
                          delta_F1_subset=d_s, contribution_to_mean=d_s / 4, error_part=e_part / 4, clean_part=c_part / 4,
                          rescued=int(rescued[e].sum()), lost=int(lost[e].sum()),
                          clean_unflagged=int(unflag[c].sum()), clean_newly_flagged=int(newflag[c].sum()),
                          a_part=float(contrib[(sub == s) & status].sum()),
                          b_part=float(contrib[(sub == s) & ~status].sum()))
    assert abs(contrib.sum() - total) < 1e-9, (contrib.sum(), total)
    assert np.all(contrib[~status & ~both] == 0)
    st0, st1 = pb_state(pred0, lab), pb_state(pred1, lab)
    states = ('closed', 'hit', 'early', 'late')
    trans = {a: {b: int((err & (st0 == a) & (st1 == b)).sum()) for b in states} for a in states}
    moved = both & (pred0 != pred1)
    gbin = np.minimum(np.where(err, lab, 0), 9)
    out = dict(delta=float(total), rescued=int(rescued.sum()), lost=int(lost.sum()),
               clean_unflagged=int(unflag.sum()), clean_newly_flagged=int(newflag.sum()),
               a_part=float(contrib[status].sum()), b_part=float(contrib[~status].sum()),
               a_error_part=float(contrib[status & err].sum()), a_clean_part=float(contrib[status & ~err].sum()),
               rescued_a=int((rescued & status).sum()), rescued_b=int((rescued & ~status).sum()),
               lost_a=int((lost & status).sum()), lost_b=int((lost & ~status).sum()),
               status_changes=dict(error_opened=int((err & ~o0 & o1).sum()), error_closed=int((err & o0 & ~o1).sum()),
                                   clean_opened=int(newflag.sum()), clean_closed=int(unflag.sum())),
               moved_both_open=dict(error=int((moved & err).sum()), clean=int((moved & ~err).sum()),
                                    error_later=int((moved & err & (pred1 > pred0)).sum()),
                                    error_earlier=int((moved & err & (pred1 < pred0)).sum()),
                                    clean_later=int((moved & ~err & (pred1 > pred0)).sum()),
                                    clean_earlier=int((moved & ~err & (pred1 < pred0)).sum())),
               error_transitions=trans, per_subset=per_sub,
               by_gold_step={str(g) if g < 9 else '9+': dict(
                   n_error=int((err & (gbin == g)).sum()),
                   rescued_a=int((rescued & status & (gbin == g)).sum()), rescued_b=int((rescued & ~status & (gbin == g)).sum()),
                   lost_a=int((lost & status & (gbin == g)).sum()), lost_b=int((lost & ~status & (gbin == g)).sum()),
                   points=float(contrib[err & (gbin == g)].sum())) for g in range(10)},
               by_length={B.len_names[q]: dict(
                   n_answers=int((B.lenbin == q).sum()), n_error=int((err & (B.lenbin == q)).sum()),
                   rescued=int((rescued & (B.lenbin == q)).sum()), lost=int((lost & (B.lenbin == q)).sum()),
                   clean_unflagged=int((unflag & (B.lenbin == q)).sum()),
                   clean_newly_flagged=int((newflag & (B.lenbin == q)).sum()),
                   opened_before=int((o0 & (B.lenbin == q)).sum()), opened_after=int((o1 & (B.lenbin == q)).sum()),
                   points=float(contrib[B.lenbin == q].sum()),
                   a_points=float(contrib[(B.lenbin == q) & status].sum()),
                   b_points=float(contrib[(B.lenbin == q) & ~status].sum())) for q in range(len(B.len_names))})
    sets = dict(rescued=rescued, lost=lost, unflag=unflag, newflag=newflag, changed=pred0 != pred1, contrib=contrib,
                status=status)
    return out, sets


def hybrid_split(S, pred0, pred1):
    """Metric-level Shapley split with bootstrap CIs. Ha: arm's open/closed status, SynCal's first flag where both
    opened. Hb: SynCal's status, arm's first flag where both opened. Both keep the matched opened count."""
    both = (pred0 >= 0) & (pred1 >= 0)
    Ha = pred1.copy(); Ha[both] = pred0[both]
    Hb = pred0.copy(); Hb[both] = pred1[both]
    f = {k: S.score(pred=p)['_boot']['F1'] for k, p in (('S', pred0), ('A', pred1), ('Ha', Ha), ('Hb', Hb))}
    a = .5 * ((f['Ha'] - f['S']) + (f['A'] - f['Hb']))
    b = .5 * ((f['A'] - f['Ha']) + (f['Hb'] - f['S']))
    return dict(a_status=dict(delta=float(a[0]), ci=L.ci(a)), b_moved=dict(delta=float(b[0]), ci=L.ci(b)),
                a_first=dict(a=float(f['Ha'][0] - f['S'][0]), b=float(f['A'][0] - f['Ha'][0])),
                b_first=dict(b=float(f['Hb'][0] - f['S'][0]), a=float(f['A'][0] - f['Hb'][0])))


def jaccard(x, y, n_eligible):
    i, u = int((x & y).sum()), int((x | y).sum())
    nx, ny = int(x.sum()), int(y.sum())
    ei = nx * ny / n_eligible if n_eligible else float('nan')
    return dict(n_a=nx, n_b=ny, inter=i, union=u, jaccard=float(i / u) if u else float('nan'),
                expected_inter_random=float(ei),
                expected_jaccard_random=float(ei / (nx + ny - ei)) if (nx + ny - ei) > 0 else float('nan'))


def label_free_profile(B, s, flags):
    """Label-free descriptors of an arm: first-flag position, length association, score position profile."""
    pred = L.pb_predict(flags, B.off)
    opened = pred >= 0
    amax = G.answer_max(B.gap, s, B.off)
    z = (s - s.mean()) / s.std()
    prof = [float(np.median(z[np.minimum(B.pos, 9) == j])) for j in range(10)]
    gprof = [float(np.median(z[B.gap & (np.minimum(B.pos, 9) == j)])) for j in range(10)]
    rel = pred[opened] / np.maximum(B.n[opened] - 1, 1)
    return dict(opened=int(opened.sum()), flagged_steps=int(flags.sum()),
                mean_first_flag=float(pred[opened].mean()), median_first_flag=float(np.median(pred[opened])),
                mean_rel_first_flag=float(rel.mean()),
                first_flag_hist=np.bincount(np.minimum(pred[opened], 9), minlength=10).tolist(),
                mean_len_opened=float(B.n[opened].mean()),
                spearman_answer_max_vs_length=float(spearmanr(amax, B.n)[0]),
                spearman_step_score_vs_pos=float(spearmanr(s, B.pos)[0]),
                median_z_by_pos=prof, median_z_by_pos_gap=gprof)


def answer_auc(B, s):
    """LABEL-USING: AUC of the answer max over GAP candidates, erroneous (PB lab >= 0 / PRMB any error) vs clean."""
    from scipy.stats import rankdata
    amax = G.answer_max(B.gap, s, B.off)
    pos = (B.data.lab >= 0) if B.bench == 'processbench' else (G.counts(B.data.err, B.off) > 0)
    r = rankdata(amax)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
