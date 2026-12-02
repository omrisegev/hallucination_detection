"""PRMBench dev: arms and head swaps at exactly SynCal's number of flagged official steps."""
import os, importlib.util, numpy as np
V = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('r', os.path.join(V, '../ssl_position_recalibration_dev_v1_2026-12-01/run.py')); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
L = R.L
z = np.load(os.path.join(V, 'prmbench_arm_scores.npz'), allow_pickle=False)
d = np.load(os.path.join(V, '../ssl_feature_diagnostics_v1_2026-11-26/replay/prmbench_dev.npz'), allow_pickle=False)
off, err, keep = d['off'], d['err'].astype(bool), d['keep'].astype(bool)
def at_count(gap, s2, nflag):
    v = np.sort(s2[gap & keep])[::-1]; tau = (v[nflag - 1] + v[nflag]) / 2
    return gap & (s2 > tau)
base = z['syncal_gap'] & (z['syncal_s2'] > float(z['syncal_tau']))
nflag = int((base & keep).sum())
print('SynCal PRMScore %.2f, flagged official steps %d (%.4f)' % (L.prmscore(err, base, keep, off), nflag, nflag / keep.sum()))
for arm in ('step_position', 'step_and_token_position'):
    for name, gap, s2 in (('new within-answer + old global', z[f'{arm}_gap'], z['syncal_s2']),
                          ('old within-answer + new global', z['syncal_gap'], z[f'{arm}_s2']),
                          ('new within-answer + new global', z[f'{arm}_gap'], z[f'{arm}_s2'])):
        f = at_count(gap, s2, nflag)
        print(f'{arm:24s} {name:32s} flags={int((f & keep).sum())} PRMScore={L.prmscore(err, f, keep, off):.2f}')
