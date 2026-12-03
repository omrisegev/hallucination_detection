"""LABEL-FREE exploration 1: rebuild the pseudo-benchmark, reproduce Rule C's beta / tau, and describe how the
pseudo-benchmark and the real (unlabeled) dev answers vary with PB subset, #GAP candidates m, length n and position."""
import sys, time, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP2')
import p2lib as P

t0 = time.time(); OUTD = {}
for bench in ('processbench', 'prmbench'):
    X = P.build(bench); Q, R = X['Q'], X['R']
    pickle.dump({k: X[k] for k in ('Q', 'R', 'sg_sign', 'bench')}, open(f'{P.OUT}/DATA_{bench}.pkl', 'wb'))
    ref = P.ref_clean_flagged(Q)
    curve = np.array([P.pmetric(bench, Q['f'] & (Q['sg'] > P.qtau(ref, b)), Q) for b in P.GRID])
    beta = P.argmax_largest(curve); tau = P.qtau(ref, beta)
    flR = R['f'] & (R['sg'] > tau)
    print(f'\n=== {bench}: pairs {Q["npair"]}, Rule C reproduced beta {beta} tau {tau:.4f} pseudo max {curve.max():.3f}; '
          f'real 0-flag {P.zero_share(flR, R["off"]):.4f}  ({time.time() - t0:.0f}s)')
    npair = Q['npair']; offQ = Q['off']
    flQ = Q['f'] & (Q['sg'] > tau); keptQ = P.gap_count(flQ, offQ) > 0
    predQ = P.L.pb_predict(flQ, offQ); hitQ = predQ == Q['kerr']
    mQ = Q['m']; mR = R['m']
    # ---- by GAP count m
    print('  by m: [m, #pseudo-clean, clean open, wrong open, wrong exact hit | #real, real open]')
    for mm in range(1, 9):
        c = (mQ[:npair] == mm); w = (mQ[npair:] == mm); r = mR == mm
        if c.sum() + r.sum() == 0: continue
        print(f'   m={mm}: {c.sum():5d} {keptQ[:npair][c].mean() if c.any() else np.nan:.3f} '
              f'{keptQ[npair:][w].mean() if w.any() else np.nan:.3f} {hitQ[npair:][w].mean() if w.any() else np.nan:.3f} | '
              f'{r.sum():5d} {(P.gap_count(flR, R["off"]) > 0)[r].mean() if r.any() else np.nan:.3f}')
    mb = mR >= 9
    print(f'   m>=9 real {mb.sum()} open {(P.gap_count(flR, R["off"]) > 0)[mb].mean() if mb.any() else np.nan}')
    # ---- by subset (PB)
    if bench == 'processbench':
        print('  by subset: [#pairs, pseudo-clean flagged sg q50/q75, real flagged sg q50/q75, real open share, real n mean, pseudo len mean]')
        for s in P.L.SUBSETS:
            cq = (Q['sub'][:npair] == s); stepc = np.repeat(np.r_[cq, np.zeros(npair, bool)], np.diff(offQ)) & Q['f']
            rr = R['sub'] == s; stepr = np.repeat(rr, R['n']) & R['f']
            print(f'   {s:14s} {cq.sum():5d}  {np.quantile(Q["sg"][stepc], .5):.3f}/{np.quantile(Q["sg"][stepc], .75):.3f}  '
                  f'{np.quantile(R["sg"][stepr], .5):.3f}/{np.quantile(R["sg"][stepr], .75):.3f}  '
                  f'{(P.gap_count(flR, R["off"]) > 0)[rr].mean():.3f}  {R["n"][rr].mean():.2f}  {Q["plen"][:npair][cq].mean():.2f}')
    # ---- by real length quintile
    edges = np.quantile(R['n'], [.2, .4, .6, .8]); stR = np.searchsorted(edges, R['n'])
    stQp = np.searchsorted(edges, Q['npar'][:npair]); stQo = np.searchsorted(edges, Q['plen'][:npair])
    print('  length strata edges', edges, ' real count', np.bincount(stR).tolist(), ' pairs by parent n', np.bincount(stQp, minlength=5).tolist(),
          ' pairs by own len', np.bincount(stQo, minlength=5).tolist())
    print('  by stratum [real open, real flagged sg q50/q90 | pseudo-clean (by parent n) flagged sg q50/q90]')
    for s in range(5):
        rr = stR == s; stepr = np.repeat(rr, R['n']) & R['f']
        cq = stQp == s; stepc = np.repeat(np.r_[cq, np.zeros(npair, bool)], np.diff(offQ)) & Q['f']
        print(f'   s{s}: {(P.gap_count(flR, R["off"]) > 0)[rr].mean():.3f}  {np.quantile(R["sg"][stepr], .5):.3f}/{np.quantile(R["sg"][stepr], .9):.3f} | '
              f'{np.quantile(Q["sg"][stepc], .5):.3f}/{np.quantile(Q["sg"][stepc], .9):.3f}')
    # ---- by relative position (full answer)
    bins = np.array([.2, .4, .6, .8])
    print('  by rel position (full answer): [real flagged sg q50/q90, n | pseudo-clean flagged sg q50/q90, n]')
    rb = np.searchsorted(bins, R['rel']); qb = np.searchsorted(bins, Q['rel_full'])
    cstep = np.repeat(np.r_[np.ones(npair, bool), np.zeros(npair, bool)], np.diff(offQ))
    for b in range(5):
        a = (rb == b) & R['f']; c = (qb == b) & Q['f'] & cstep
        print(f'   r{b}: {np.quantile(R["sg"][a], .5):.3f}/{np.quantile(R["sg"][a], .9):.3f} {a.sum():5d} | '
              f'{np.quantile(Q["sg"][c], .5):.3f}/{np.quantile(Q["sg"][c], .9):.3f} {c.sum():5d}')
    OUTD[bench] = dict(beta=beta, tau=tau, curve=curve.tolist())
print('total', time.time() - t0)
json.dump(OUTD, open(f'{P.OUT}/EXPLORE1.json', 'w'))
