"""How small can the synthetic pseudo-benchmark be? (descriptive analysis, 2026-11-20; rule C itself is unchanged)

For each budget m (number of synthetic children = pseudo pairs; each child costs one teacher-forced pass), draw m pairs
at random (stratified by PB subset / proportional), re-run rule C's label-free selection on that subsample only
(beta = argmax of the pseudo-metric over the .01 grid, ties -> largest; tau = (1 - beta) quantile of sg over GAP-flagged
pseudo-clean steps), and apply tau to the real answers. Real metrics on DEV (the selection data of rule C) and on TEST
(already used once by the frozen runs; reported descriptively). Also V3-only and V4-only pools.

The vectorised pseudo-metrics are checked against ssl_lib.pb_metrics / prmscore and against agentS2's beta on the full set.
Run:  cd $WS && HD_ROOT=$WS/hd python <this file>
"""
import json, sys, time
from pathlib import Path

import numpy as np

WS = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws')
HERE = Path(__file__).resolve().parent; OUT = HERE / 'out'
sys.path.insert(0, str(WS / 'agentX1'))
from common import load_dev, RA, L, D, WDIR, GOLD  # noqa: E402

GRID = np.round(np.arange(0, 1.0001, .01), 2)
REPS = 200
SEED = 20261120
REF = {'processbench': dict(dev=40.98, test=38.98, name='label-free pi-hat gate'),
       'prmbench': dict(dev=68.33, test=68.17, name='no gate')}
BETA_S2 = {'processbench': .51, 'prmbench': .46}


def pseudo_tables(z):
    kerr, plen, pf, psg = z['pseudo_kerr'], z['pseudo_len'], z['pseudo_flags'].astype(bool), z['pseudo_sg']
    off = np.r_[0, np.cumsum(plen)].astype(np.int64); n = len(plen); npair = n // 2
    assert (kerr[:npair] < 0).all() and (kerr[npair:] >= 0).all()
    # per pseudo answer: max sg over GAP-flagged steps (clean); for wrong: max over flagged steps before k, sg_k, flagged_k
    maxF = np.full(n, -np.inf); maxBefore = np.full(n, -np.inf); sgk = np.full(n, -np.inf); fk = np.zeros(n, bool)
    for a in range(n):
        lo, hi = off[a], off[a + 1]; f = pf[lo:hi]; s = psg[lo:hi]
        if f.any(): maxF[a] = s[f].max()
        if kerr[a] >= 0:
            k = kerr[a]; fb = f[:k]
            if fb.any(): maxBefore[a] = s[:k][fb].max()
            fk[a] = f[k]; sgk[a] = s[k]
    sub = np.array([u.rsplit('-', 1)[0] for u in z['pseudo_parent']])
    return dict(kerr=kerr, off=off, pf=pf, psg=psg, npair=npair, maxF=maxF, maxBefore=maxBefore, sgk=sgk, fk=fk, sub=sub,
                fam=z['pseudo_family'])


def pseudo_pb_f1(T, idx_pairs, taus):
    """Average F1 over subsets for each tau (vectorised pb_metrics)."""
    c = idx_pairs; w = idx_pairs + T['npair']
    out = np.zeros(len(taus)); ns = 0
    for s in L.SUBSETS:
        cs = c[T['sub'][c] == s]; ws = w[T['sub'][w] == s]
        if len(cs) == 0 or len(ws) == 0:
            continue
        ns += 1
        ca = 100 * (T['maxF'][cs][None, :] <= taus[:, None]).mean(1)
        hit = T['fk'][ws][None, :] & (T['maxBefore'][ws][None, :] <= taus[:, None]) & (T['sgk'][ws][None, :] > taus[:, None])
        ea = 100 * hit.mean(1)
        out += np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-12), 0)
    return out / len(L.SUBSETS)


def pseudo_prmscore(T, idx_pairs, taus):
    ans = np.r_[idx_pairs, idx_pairs + T['npair']]
    rows = np.concatenate([np.arange(T['off'][a], T['off'][a + 1]) for a in ans])
    err = np.zeros(len(T['pf']), bool); w = ans[T['kerr'][ans] >= 0]; err[T['off'][w] + T['kerr'][w]] = True
    e, f, s = err[rows], T['pf'][rows], T['psg'][rows]
    V = np.sort(s[f & ~e]); E = np.sort(s[f & e]); nV = int((~e).sum()); nE = int(e.sum())
    fn = len(V) - np.searchsorted(V, taus, side='right'); tn = len(E) - np.searchsorted(E, taus, side='right')
    tp = nV - fn; fp = nE - tn
    return L.official_from_counts(np.stack([tp, fp, tn, fn], -1))


def select_tau(bench, T, idx_pairs):
    c_rows = np.concatenate([np.arange(T['off'][a], T['off'][a + 1]) for a in idx_pairs])
    refv = T['psg'][c_rows][T['pf'][c_rows]]
    if len(refv) == 0:
        return np.nan, np.nan
    taus = np.array([-np.inf if b >= 1 else (refv.max() if b <= 0 else np.quantile(refv, 1 - b)) for b in GRID])
    cur = pseudo_pb_f1(T, idx_pairs, taus) if bench == 'processbench' else pseudo_prmscore(T, idx_pairs, taus)
    best = GRID[np.flatnonzero(cur >= cur.max() - 1e-12)].max()
    return float(best), float(taus[list(GRID).index(best)])


def real_metric(bench, P, f, sg, tau, key):
    return RA.score_flags(P, f & (sg > tau))[key]


def main():
    t0 = time.time(); RES = {}
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    labels = json.load(open(WDIR / 'inputs' / 'prmbench_C_labels.json'))
    gold = {g['uid']: g for g in json.load(open(GOLD))}
    for bench, ph1 in (('processbench', 'PHASE1_TEST_FLAGS.npz'), ('prmbench', 'PRMB_PHASE1_TEST_FLAGS.npz')):
        key = 'F1' if bench == 'processbench' else 'PRMScore'
        B = load_dev(bench, draws=10); Cd, f0 = B['Cd'], B['f0']
        sgd = B['sgC'] * (1. if np.corrcoef(B['sgC'], B['s0'])[0, 1] >= 0 else -1.)
        C = D.load_pool(WDIR, bench, 'C', split, gold, labels); Tt = C.subset(C.side == 'test')
        P1 = np.load(OUT / ph1); assert (P1['uids'] == Tt.uids).all()
        z = np.load(WS / f'agentS2/out/RULES_{bench}.npz', allow_pickle=True)
        T = pseudo_tables(z); allp = np.arange(T['npair'])
        # ---- checks: vectorised pseudo metric == ssl_lib on the full set; full-set beta == agentS2's
        b_full, tau_full = select_tau(bench, T, allp)
        assert abs(b_full - BETA_S2[bench]) < 1e-9, (bench, b_full)
        kerr, off = T['kerr'], T['off']
        for tau in (tau_full, tau_full - .3, tau_full + .3):
            fl = T['pf'] & (T['psg'] > tau)
            if bench == 'processbench':
                ref = L.pb_metrics(L.pb_predict(fl, off), kerr, T['sub'])['average F1']
                mine = pseudo_pb_f1(T, allp, np.array([tau]))[0]
            else:
                err = np.zeros(len(fl), bool); w = kerr >= 0; err[off[:-1][w] + kerr[w]] = True
                ref = L.prmscore(err, fl, np.ones(len(fl), bool), off); mine = float(pseudo_prmscore(T, allp, np.array([tau]))[0])
            assert abs(ref - mine) < 1e-9, (bench, tau, ref, mine)
        full_dev = real_metric(bench, Cd, f0, sgd, tau_full, key)
        full_test = real_metric(bench, Tt, P1['f0'], P1['sgT'], tau_full, key)
        # ---- strata for proportional sampling
        subs = T['sub'][:T['npair']]; fam = T['fam'][:T['npair']]
        sizes = [25, 50, 100, 200, 400, 800, 1600] + ([3200] if T['npair'] > 3200 else []) + [T['npair']]
        rng = np.random.default_rng(SEED)
        cache = {}

        def ev(tau):
            if tau not in cache:
                cache[tau] = (real_metric(bench, Cd, f0, sgd, tau, key), real_metric(bench, Tt, P1['f0'], P1['sgT'], tau, key))
            return cache[tau]

        def draw(pool, m):
            if m >= len(pool):
                return pool
            if bench != 'processbench':
                return rng.choice(pool, m, replace=False)
            out = []
            for s in L.SUBSETS:
                ps = pool[subs[pool] == s]; q = max(1, int(round(m * len(ps) / len(pool))))
                out.append(rng.choice(ps, min(q, len(ps)), replace=False))
            return np.concatenate(out)

        R = dict(n_pairs_full=int(T['npair']), n_pairs_V3=int((fam == 'V3').sum()), n_pairs_V4=int((fam == 'V4').sum()),
                 n_pseudo_answers=int(2 * T['npair']), n_pseudo_steps=int(off[-1]),
                 n_pseudo_clean_flagged_steps=int(T['pf'][:off[T['npair']]].sum()),
                 full=dict(beta=b_full, tau=tau_full, dev=full_dev, test=full_test),
                 reference=REF[bench], curves={})
        for poolname, pool in (('all', allp), ('V3_only', allp[fam == 'V3']), ('V4_only', allp[fam == 'V4'])):
            rows = {}
            for m in sizes:
                if m > len(pool) and m != T['npair']:
                    continue
                m_eff = min(m, len(pool)); reps = 1 if m_eff >= len(pool) else REPS
                betas, taus, dv, ts = [], [], [], []
                for _ in range(reps):
                    idx = draw(pool, m_eff); b, tau = select_tau(bench, T, idx)
                    d_, t_ = ev(tau); betas.append(b); taus.append(tau); dv.append(d_); ts.append(t_)
                dv, ts = np.array(dv), np.array(ts)
                q = lambda x: [float(np.percentile(x, p)) for p in (5, 50, 95)]
                rows[str(m_eff)] = dict(reps=reps, beta_q=q(betas), tau_q=q(taus), dev_q=q(dv), test_q=q(ts),
                                        dev_share_beats_ref=float(np.mean(dv > REF[bench]['dev'])),
                                        test_share_beats_ref=float(np.mean(ts > REF[bench]['test'])))
                print(bench, poolname, m_eff, rows[str(m_eff)], f'{time.time() - t0:.0f}s', flush=True)
            R['curves'][poolname] = rows
        RES[bench] = R
    json.dump(RA.rnd(RES, 4), open(OUT / 'SIZE_CURVE.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
