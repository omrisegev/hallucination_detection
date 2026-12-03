"""LABEL-FREE exploration 1: Rule C reproduction on the pseudo-benchmark, then step-level fused keep scores
c = cos(th) z(sg) + sin(th) z(x), x in {s0 (head 1), sC broadcast, s0 + sC}, threshold = (1 - beta) quantile of c over
GAP-flagged pseudo-clean steps; pseudo-metric (PB style / PRMScore style) over the beta grid for each th.
Standardisation of every score uses the REAL dev pool (label-free)."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    npair = ps['npair']; offp = ps['off']; nclean_rows = offp[npair]
    isclean_row = np.arange(offp[-1]) < nclean_rows
    # --- Rule C reproduction
    refv = ps['sg'][isclean_row & ps['f']]
    curve = [P3.pmetric(bench, ps['f'] & (ps['sg'] > P3.qtau(refv, b)), ps) for b in P3.GRID]
    b, mx = P3.pick(curve); tau = P3.qtau(refv, b)
    flr = real['f0'] & (real['sg'] > tau)
    assert np.array_equal(flr, real['flagsC'])
    R[bench] = dict(ruleC=dict(beta=b, tau=tau, pmax=mx))
    print(bench, 'Rule C repro beta', b, 'tau', round(tau, 4), 'pmax', round(mx, 3), 'real 0-flag', round(P3.zero_share(flr, real['off']), 4))
    # --- standardisers from the real pool
    mu_sg, sd_sg = real['sg'].mean(), real['sg'].std(); sd_s0 = real['s0'].std(); m_s0 = real['s0'].mean()
    sC_r = P3.L.expand(real['sC'], real['off']); mu_sC, sd_sC = real['sC'].mean(), real['sC'].std()
    zr = dict(sg=(real['sg'] - mu_sg) / sd_sg, s0=(real['s0'] - m_s0) / sd_s0, sC=(sC_r - mu_sC) / sd_sC)
    zp = dict(sg=(ps['sg'] - mu_sg) / sd_sg, s0=(ps['s'] - m_s0) / sd_s0, sC=(P3.L.expand(ps['sA'], offp) - mu_sC) / sd_sC)
    print('  real corr sg,s0 %.3f sg,sC %.3f s0,sC %.3f' % (np.corrcoef(zr['sg'], zr['s0'])[0, 1], np.corrcoef(zr['sg'], zr['sC'])[0, 1], np.corrcoef(zr['s0'], zr['sC'])[0, 1]))
    out = {}
    for name in ('s0', 'sC'):
        rows = []
        for th in np.round(np.linspace(-.5, .5, 21) * np.pi, 4):
            c = np.cos(th) * zp['sg'] + np.sin(th) * zp[name]; cr = np.cos(th) * zr['sg'] + np.sin(th) * zr[name]
            ref = c[isclean_row & ps['f']]
            cv = [P3.pmetric(bench, ps['f'] & (c > P3.qtau(ref, bb)), ps) for bb in P3.GRID]
            bb, m = P3.pick(cv); t = P3.qtau(ref, bb); fl = real['f0'] & (cr > t)
            rows.append(dict(th_over_pi=round(th / np.pi, 3), beta=bb, pmax=round(m, 3), real_zero=round(P3.zero_share(fl, real['off']), 4),
                             real_keep=round(fl.sum() / real['f0'].sum(), 4), same_as_C=round(float(np.mean(fl[real['f0']] == real['flagsC'][real['f0']])), 4)))
        out[name] = rows
        print('  x =', name)
        for r_ in rows: print('    ', r_)
    R[bench]['fused'] = out
json.dump(P3.RA.rnd(R, 5), open(f'{P3.OUT}/E1_EXPLORE.json', 'w'), indent=1)
