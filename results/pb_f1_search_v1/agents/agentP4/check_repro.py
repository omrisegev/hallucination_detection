"""LABEL-FREE: the design harness must reproduce Rule C (prefix 0..k, all pairs, official pseudo-metric)."""
import sys, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP4')
import design as DG
WS = DG.WS
for bench in ('processbench', 'prmbench'):
    Z = DG.load(bench); r = DG.choose(bench, Z)
    R = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz')
    fl = Z['real_f0'] & (Z['real_sg'] > r['tau'])
    print(bench, 'beta', r['beta'], 'tau', round(r['tau'], 5), 'pseudo', round(r['pseudo_max'], 4), 'flags==flagsC', bool(np.array_equal(fl, R['flagsC'])),
          DG.real_stats(Z, r['tau']))
