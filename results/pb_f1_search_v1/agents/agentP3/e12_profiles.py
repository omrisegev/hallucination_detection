"""LABEL-FREE check 12: per-answer-z channel profiles (R0 = X0 of load_dev) at the steps whose report changes:
INTER (V1) later moves: Rule C's step i vs V1's step j; B1LOC (V3) earlier moves: V3's step e vs Rule C's step i.
Reference signature (SSL summary sec. 7, PRMBench, existing knowledge): first error = jump on all channels
(chosen_surprisal .95, realized_drv 1.03, realized_z .73, bocpd .75); later errors = raised level (q15_H1 .47) without a
jump (realized_z -.25)."""
import sys, pickle, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L
CH = {'q15_H1': 0, 'chosen_surprisal': 2, 'bocpd_p0': 10, 'realized_z': 11, 'realized_drv': 12}
for bench in ('processbench', 'prmbench'):
    B = P3.load_dev(bench, draws=10); X0 = B['X0']; off = B['Cd'].off; s0 = B['s0']
    Z = np.load(f'{P3.OUT}/RULES_P3_{bench}.npz'); pC = L.pb_predict(Z['flagsC'], off)
    for nm, key, cmp in (('V1 later', 'V1', 'later'), ('V3 earlier', 'V3', 'earlier')):
        pV = L.pb_predict(Z[key], off)
        sel = np.flatnonzero((pV > pC) & (pC >= 0)) if cmp == 'later' else np.flatnonzero((pV < pC) & (pV >= 0))
        a = off[:-1][sel]
        rows_C = a + pC[sel]; rows_V = a + pV[sel]
        def prof(rows): return ' '.join(f'{k}={X0[rows, c].mean():+.2f}' for k, c in CH.items()) + f' s0={s0[rows].mean():+.2f}'
        print(f'{bench:12s} {nm:10s} n={len(sel):3d}  RuleC step: {prof(rows_C)}')
        print(f'{"":12s} {"":10s}        variant step: {prof(rows_V)}')
    # reference: all C-reported steps and all other steps
    op = pC >= 0; rows = off[:-1][op] + pC[op]
    print(f'{bench:12s} all C-reported n={op.sum()}: ' + ' '.join(f'{k}={X0[rows, c].mean():+.2f}' for k, c in CH.items()))
