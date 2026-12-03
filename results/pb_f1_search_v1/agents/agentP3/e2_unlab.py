"""LABEL-FREE: real dev joint distribution of Rule C's open decision with sC deciles, length, and flag structure."""
import sys, pickle, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    off = real['off']; f0 = real['f0']; fC = real['flagsC']; sg = real['sg']; sC = real['sC']; n = real['n']
    openC = np.add.reduceat(fC.astype(int), off[:-1]) > 0
    m = np.array([sg[a:b][f0[a:b]].max() for a, b in zip(off[:-1], off[1:])])
    nflag = np.add.reduceat(f0.astype(int), off[:-1]); nkept = np.add.reduceat(fC.astype(int), off[:-1])
    dec = np.searchsorted(np.quantile(sC, np.linspace(.1, .9, 9)), sC)
    print(bench, 'N', len(n), 'open share C', openC.mean().round(3), 'corr(m, sC) %.3f' % np.corrcoef(m, sC)[0, 1],
          'spearman', round(float(P3.L.auroc(openC, sC)), 3), '(AUROC of sC for C-open)')
    print('  open share by sC decile', [round(openC[dec == d].mean(), 2) for d in range(10)])
    q = np.searchsorted(np.quantile(n, [.2, .4, .6, .8]), n)
    print('  open share by length quintile', [round(openC[q == d].mean(), 2) for d in range(5)], 'sC mean by quintile', [round(sC[q == d].mean(), 2) for d in range(5)])
    print('  #GAP flags dist', np.bincount(np.minimum(nflag, 6)).tolist(), ' #kept dist', np.bincount(np.minimum(nkept, 6)).tolist())
    # location: earliest kept flag vs earliest f0 flag among C-open
    pC = P3.L.pb_predict(fC, off); p0 = P3.L.pb_predict(f0, off)
    print('  among C-open: earliest kept == earliest GAP flag share', round(float(np.mean(pC[openC] == p0[openC])), 3),
          ' rel pos of earliest kept', round(float(np.mean(pC[openC] / np.maximum(n[openC] - 1, 1))), 3), ' of earliest GAP', round(float(np.mean(p0 / np.maximum(n - 1, 1))), 3))
