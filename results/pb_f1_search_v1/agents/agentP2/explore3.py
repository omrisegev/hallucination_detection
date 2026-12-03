"""LABEL-FREE exploration 3: stability of per-stratum optimal taus on the pseudo-benchmark (parent question-group
bootstrap, 200 draws). For PB subsets and parent-length strata: per-stratum pseudo argmax tau (expressed as an absolute
tau so strata are comparable) vs the global argmax tau in the same draw. Also the per-stratum pseudo curves."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP2')
import p2lib as P
import fam as F

TAUS = np.round(np.arange(-1, 6.0001, .05), 2)     # absolute tau grid


def stratum_curves(E, Q, lab, amask_draw_w):
    """Weighted (bootstrap) per-stratum pseudo metric over the absolute tau grid. For PB the per-stratum metric is the
    mean over subsets of HM inside the stratum (for subset strata = that subset's HM). PRMB: PRMScore inside stratum."""
    out = {}
    for s in np.unique(lab):
        am = (lab == s)
        cv = []
        for t in TAUS:
            fl = Q['f'] & (Q['sg'] > t)
            cv.append(weighted_metric(E, Q, fl, am, amask_draw_w))
        out[s] = np.array(cv)
    return out


def weighted_metric(E, Q, fl, am, w):
    """Pseudo metric on answers am with answer weights w (bootstrap counts)."""
    pred = E.predict(fl); ww = w * am
    if E.bench == 'processbench':
        vals = []
        for s in P.L.SUBSETS:
            e = (E.sub == s) & E.isw; k = (E.sub == s) & ~E.isw
            we, wk = ww[e], ww[k]
            if we.sum() == 0 or wk.sum() == 0: continue
            ea = 100 * np.sum(we * (pred[e] == E.kerr[e])) / we.sum(); ca = 100 * np.sum(wk * (pred[k] == -1)) / wk.sum()
            vals.append(2 * ea * ca / (ea + ca) if ea + ca else 0.)
        return float(np.mean(vals)) if vals else np.nan
    C = L_counts(E, fl) * ww[:, None]
    return float(P.L.official_from_counts(C.sum(0)))


def L_counts(E, fl):
    return P.L.counts_by_answer(E.err, fl, np.ones(len(fl), bool), E.off).astype(float)


def main():
    rng = np.random.default_rng(20261122); RES = {}
    for bench in ('processbench', 'prmbench'):
        X = pickle.load(open(f'{P.OUT}/DATA_{bench}.pkl', 'rb')); Q, R = X['Q'], X['R']; E = F.Pseudo(Q, bench)
        npair = Q['npair']; grp = R['group'][Q['pj'][:npair]]; ug, gi = np.unique(grp, return_inverse=True)
        edges = np.quantile(R['n'], [.2, .4, .6, .8])
        strata = {'parent_n': np.searchsorted(edges, Q['npar'])}
        if bench == 'processbench': strata['subset'] = Q['sub']
        res = {}
        # precompute flags for each tau once
        FL = [Q['f'] & (Q['sg'] > t) for t in TAUS]
        PRED = [E.predict(fl) for fl in FL]
        if bench == 'prmbench': CNT = [L_counts(E, fl) for fl in FL]
        def metric_w(i, am, w):
            if bench == 'processbench':
                pred = PRED[i]; ww = w * am; vals = []
                for s in P.L.SUBSETS:
                    e = (E.sub == s) & E.isw; k = (E.sub == s) & ~E.isw
                    we, wk = ww[e], ww[k]
                    if we.sum() == 0 or wk.sum() == 0: continue
                    ea = 100 * np.sum(we * (pred[e] == E.kerr[e])) / we.sum(); ca = 100 * np.sum(wk * (pred[k] == -1)) / wk.sum()
                    vals.append(2 * ea * ca / (ea + ca) if ea + ca else 0.)
                return float(np.mean(vals)) if vals else np.nan
            return float(P.L.official_from_counts((CNT[i] * (w * am)[:, None]).sum(0)))
        for name, lab in strata.items():
            levels = np.unique(lab)
            draws = []
            for d in range(201):
                cnt = np.ones(len(ug)) if d == 0 else np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(float)
                w = np.r_[cnt[gi], cnt[gi]]
                glob = np.array([metric_w(i, np.ones(E.na, bool), w) for i in range(len(TAUS))])
                row = dict(glob=float(TAUS[np.nanargmax(glob)]))
                for s in levels:
                    cv = np.array([metric_w(i, lab == s, w) for i in range(len(TAUS))])
                    row[str(s)] = float(TAUS[np.nanargmax(cv)])
                    if d == 0: row[f'curve_{s}'] = cv
                draws.append(row)
            pt = draws[0]; bs = draws[1:]
            summ = {'global': dict(point=pt['glob'], q=np.quantile([b['glob'] for b in bs], [.1, .5, .9]).tolist())}
            for s in levels:
                v = np.array([b[str(s)] for b in bs]); dv = v - np.array([b['glob'] for b in bs])
                summ[str(s)] = dict(point=pt[str(s)], q=np.quantile(v, [.1, .5, .9]).tolist(), diff_vs_global_q=np.quantile(dv, [.1, .5, .9]).tolist(),
                                    n_pairs=int((lab[:npair] == s).sum()))
                cv = pt[f'curve_{s}']; top = np.nanmax(cv)
                summ[str(s)]['flat_within_1pt'] = [float(TAUS[np.flatnonzero(cv >= top - 1)].min()), float(TAUS[np.flatnonzero(cv >= top - 1)].max())]
            res[name] = summ
            print(bench, name, json.dumps(P.RA.rnd(summ, 3)), flush=True)
        RES[bench] = res
    json.dump(P.RA.rnd(RES, 4), open(f'{P.OUT}/EXPLORE3.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
