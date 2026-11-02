"""spectral_count_v1, as frozen in PROTOCOL.json: does PACC, a dependence-aware TELE block, or another count
conversion improve the spectral per-answer error count? Flags are always top-k of the same L-SML 8-vote ranking.

    python spec_count.py     # -> RESULTS.json, LABELLED.csv, run.log
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import csv, json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'count_calibration_v1'))
import calib as CC  # noqa: E402  (data, calibration, pb_dist, ef1_k, plug_in)
M, S1, K, S8, E = CC.M, CC.S1, CC.K, CC.S8, CC.E
REF = json.loads((HERE.parent / 'binary_voters_ensemble_v1/PRM_COUNT.json').read_text())
REPS, SEED, LK = 20, 20261101, (50, 200)
CONV = ('PCC', 'PB_MEDIAN', 'PB_MODE', 'EF1_ANSWER', 'EPRM_GLOBAL_MIN1', 'LFDR_20')


def posterior(V, psi, eta, prev):
    psi, eta = np.clip(psi, 1e-4, 1 - 1e-4), np.clip(eta, 1e-4, 1 - 1e-4)
    lo = np.full(len(V), np.log(prev / (1 - prev)))
    for j in range(V.shape[1]):
        lo += np.where(V[:, j] > 0, np.log(psi[j] / (1 - eta[j])), np.log((1 - psi[j]) / eta[j]))
    return 1 / (1 + np.exp(-lo))


def rates(V, err, m):
    e, ok = err & m, ~err & m
    return (V[e] > 0).mean(0), (V[ok] < 0).mean(0), float(e.sum() / m.sum())


def counts(c, p, use):
    """k per answer for every conversion (answers outside `use` get 1; they are not scored)."""
    off = c.off; n = len(off) - 1; rng = np.random.default_rng(0)
    ks = {m: np.ones(n, int) for m in CONV}
    steps = np.repeat(use, np.diff(off))
    grid = np.unique(np.quantile(p[steps], np.linspace(0, 1, 1000))); top1 = E.topk_flags(p, off, 1)
    t = max(grid, key=lambda t: CC.plug_in(p[steps], ((p > t) | top1)[steps]))
    above = np.add.reduceat((p > t).astype(int), off[:-1])
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        if not use[j] or b == a:
            continue
        q = p[a:b]; d = CC.pb_dist(q); cdf = np.cumsum(d)
        ks['PCC'][j] = max(1, int(np.rint(q.sum())))
        ks['PB_MEDIAN'][j] = max(1, int(np.searchsorted(cdf, .5)))
        ks['PB_MODE'][j] = max(1, int(np.argmax(d)))
        ks['EF1_ANSWER'][j] = CC.ef1_k(q, rng)
        ks['EPRM_GLOBAL_MIN1'][j] = max(1, int(above[j]))
        cm = np.cumsum(1 - np.sort(q)[::-1]) / np.arange(1, b - a + 1); ok = np.flatnonzero(cm <= .20)
        ks['LFDR_20'][j] = int(ok[-1] + 1) if len(ok) else 1
    return ks, float(t)


def evaluate(c, rank, wa, p, use, true_k, Wa=None, base=None):
    ks, t = counts(c, p, use)
    m = use & c.keep[c.off[:-1]].astype(bool)
    kh = np.add.reduceat(p, c.off[:-1])
    out = dict(spearman_sum_true=float(spearmanr(kh[m], true_k[m]).statistic), eprm_threshold=t, conv={})
    st = {}
    for name, k in ks.items():
        f = E.topk_flags(rank, c.off, k); st[name] = (wa, E.counts_by_answer(c, f) * use[:, None])
        kf = np.add.reduceat(f.astype(int), c.off[:-1])
        out['conv'][name] = dict(prmscore=S8.point(c, st[name])['gap_prmscore'], mean_flags=float(kf[m].mean()),
                                 count_mae=float(np.abs(kf - true_k)[m].mean()))
    return out, st


def main():
    c, names, C8, V = CC.load(); off = c.off
    _, ans_eval = K.eval_rows(c, 'prmbench'); ia = names.index(M.ANCHOR)
    s_l, _ = S8.fit(V, anchor=V.mean(1))
    tb = np.mean([C8[:, j] for j in range(8)], axis=0); rank = s_l + 1e-6 * tb
    wa = E.per_answer_auc(c.err, rank, off, None)
    err = c.err.astype(bool); keep = c.keep.astype(bool)
    true_k = np.add.reduceat((err & keep).astype(int), off[:-1])
    gap = M.gap_flags(c, rank); st_gap = (np.where(ans_eval, wa, np.nan), E.counts_by_answer(c, gap) * ans_eval[:, None])
    g_all = S8.point(c, st_gap)['gap_prmscore']
    S1.gate('GAP on L-SML8 ranking', g_all, REF['prmscore']['LSML8 + GAP'])
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]

    # label-free sources
    sp8 = M.spectral_binary(V, anchor=ia)
    tele = [i for i, n in enumerate(names) if n.startswith('TELE_')]; prm = [i for i, n in enumerate(names) if n.startswith('PRM_')]
    block = np.where(M.gap_flags(c, C8[:, tele].mean(1)), 1., -1.)
    V5 = np.column_stack([V[:, prm], block]); sp5 = M.spectral_binary(V5, anchor=prm.index(ia))
    P = {'SPEC8': posterior(V, sp8['psi'], sp8['eta'], float(sp8['prevalence'])),
         'SPEC5_TELEBLOCK': posterior(V5, sp5['psi'], sp5['eta'], float(sp5['prevalence']))}
    res = dict(gap=g_all, sources={})
    allans = np.ones(len(off) - 1, bool)
    stc = {}
    for n, p in P.items():
        o, st = evaluate(c, rank, wa, p, allans, true_k)
        o['calibration'], _ = CC.calibration(c, p)
        o['estimates'] = dict(prevalence=float((sp8 if n == 'SPEC8' else sp5)['prevalence']))
        for cv in CONV:
            o['conv'][cv]['minus_GAP'] = S8.boot(c, (st_gap[0], st[cv][1]), st_gap, Wa)['official']
        stc[n] = st; res['sources'][n] = o
    for n in P:
        for cv in CONV:
            res['sources'][n]['conv'][cv]['minus_SPEC8_PCC'] = S8.boot(c, (st_gap[0], stc[n][cv][1]), (st_gap[0], stc['SPEC8']['PCC'][1]), Wa)['official']
    S1.gate('SPEC8 + PCC', res['sources']['SPEC8']['conv']['PCC']['prmscore'], REF['prmscore']['LSML8 + count from spectral, all 8'])
    for n, o in res['sources'].items():
        print(n, 'ECE', round(o['calibration']['ece'], 3), 'prev', round(o['calibration']['prev_est'], 3), 'rho', round(o['spearman_sum_true'], 3),
              {cv: (round(v['prmscore'], 2), round(v['minus_GAP']['delta'], 2), np.round(v['minus_GAP']['ci'], 2).tolist()) for cv, v in o['conv'].items()}, flush=True)

    # labelled sources, per repetition on the test half
    ga = np.unique(np.asarray(c.groups), return_inverse=True)[1]; ng = ga.max() + 1
    ans_of_step = np.repeat(np.arange(len(off) - 1), np.diff(off)); keep_ans = c.keep[off[:-1]].astype(bool)
    rows = []
    for rep in range(REPS):
        rng = np.random.default_rng(SEED + rep)
        test = np.isin(ga, rng.permutation(ng)[: ng // 2]); order = rng.permutation(np.flatnonzero(~test & keep_ans))
        tsteps = test[ans_of_step]
        st_g = (wa, E.counts_by_answer(c, gap) * test[:, None]); g_t = S8.point(c, st_g)['gap_prmscore']
        o8, _ = evaluate(c, rank, wa, P['SPEC8'], test, true_k); b8 = o8['conv']['PCC']['prmscore']
        for k in LK:
            lab = np.isin(ans_of_step, order[:k]) & keep
            psi, eta, prev_l = rates(V, err, lab)
            r = (V[tsteps] > 0).mean(0)
            pacc = float(np.clip(np.mean((r - (1 - eta)) / (psi + eta - 1)), 1e-3, 1 - 1e-3))
            for n, p in ((f'PACC_L{k}', posterior(V, sp8['psi'], sp8['eta'], pacc)), (f'NB_L{k}', posterior(V, psi, eta, prev_l))):
                o, _ = evaluate(c, rank, wa, p, test, true_k)
                cal, _ = CC.calibration(c, p, tsteps, test)
                row = dict(rep=rep, source=n, gap=g_t, spec8_pcc=b8, prevalence_used=pacc if n.startswith('PACC') else prev_l,
                           ece=cal['ece'], prev_est=cal['prev_est'], prev_true=cal['prev_true'], rho=o['spearman_sum_true'])
                for cv, v in o['conv'].items():
                    row[f'{cv}_prmscore'] = v['prmscore']; row[f'{cv}_mae'] = v['count_mae']; row[f'{cv}_flags'] = v['mean_flags']
                rows.append(row)
        print('rep', rep, 'GAP', round(g_t, 2), 'SPEC8+PCC', round(b8, 2),
              {r['source']: round(r['PCC_prmscore'], 2) for r in rows[-2 * len(LK):]}, flush=True)
    lab = {}
    for n in sorted({r['source'] for r in rows}):
        R = [r for r in rows if r['source'] == n]
        lab[n] = dict(prevalence_used=float(np.mean([r['prevalence_used'] for r in R])), ece=float(np.mean([r['ece'] for r in R])),
                      rho=float(np.mean([r['rho'] for r in R])), conv={})
        for cv in CONV:
            x = np.array([r[f'{cv}_prmscore'] for r in R])
            lab[n]['conv'][cv] = dict(prmscore=float(x.mean()), minus_GAP=float((x - [r['gap'] for r in R]).mean()),
                                      wins_GAP=int((x > [r['gap'] for r in R]).sum()),
                                      minus_SPEC8_PCC=float((x - [r['spec8_pcc'] for r in R]).mean()),
                                      wins_SPEC8_PCC=int((x > [r['spec8_pcc'] for r in R]).sum()),
                                      count_mae=float(np.mean([r[f'{cv}_mae'] for r in R])), mean_flags=float(np.mean([r[f'{cv}_flags'] for r in R])))
    res['labelled'] = lab
    res['labelled_test_half_means'] = dict(GAP=float(np.mean([r['gap'] for r in rows])), SPEC8_PCC=float(np.mean([r['spec8_pcc'] for r in rows])))
    res['true_count_ceiling'] = REF['prmscore']['true count (ceiling)']
    s5 = res['sources']['SPEC5_TELEBLOCK']['conv']['PCC']['minus_SPEC8_PCC']
    res['readings'] = dict(R1=s5['ci'][0] > 0, R2=lab['PACC_L200']['conv']['PCC']['wins_SPEC8_PCC'] >= 16,
                           R3={cv: res['sources']['SPEC8']['conv'][cv]['minus_SPEC8_PCC']['ci'][0] > 0 for cv in CONV if cv != 'PCC'})
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1))
    with open(HERE / 'LABELLED.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for n, v in lab.items():
        print(n, 'prev', round(v['prevalence_used'], 3), 'ECE', round(v['ece'], 3), 'rho', round(v['rho'], 3),
              {cv: (round(x['prmscore'], 2), round(x['minus_SPEC8_PCC'], 2), x['wins_SPEC8_PCC']) for cv, x in v['conv'].items()})
    print(json.dumps(res['readings'], indent=1))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')
