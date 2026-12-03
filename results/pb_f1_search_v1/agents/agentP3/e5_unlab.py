"""LABEL-FREE: overlap of Rule C's open set with S2's pseudo-calibrated sC gate (rule A open set), real dev."""
import sys, pickle, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real = Z['real']
    R = np.load(f'{P3.WS}/agentS2/out/RULES_{bench}.npz'); oA = R['openA']; off = real['off']
    oC = np.add.reduceat(real['flagsC'].astype(int), off[:-1]) > 0
    print(bench, 'C open %.3f A open %.3f AND %.3f OR %.3f  C-only %d A-only %d' % (oC.mean(), oA.mean(), (oC & oA).mean(), (oC | oA).mean(), (oC & ~oA).sum(), (~oC & oA).sum()))
    sC = real['sC']; n = real['n']
    for nm, m in (('C-only', oC & ~oA), ('A-only', ~oC & oA), ('both', oC & oA), ('neither', ~oC & ~oA)):
        print('   %-8s n=%4d  mean sC %.2f  mean len %.1f' % (nm, m.sum(), sC[m].mean() if m.any() else np.nan, n[m].mean() if m.any() else np.nan))
