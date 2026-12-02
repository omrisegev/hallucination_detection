"""Label-free stability of SynCal's threshold: resample synthetic pairs by parent answer, re-select tau with the
archived calibrate(), and map each tau to the share of real PB dev answers it opens. No correctness labels used."""
import os, importlib.util, numpy as np
V = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('r', os.path.join(V, '../ssl_position_recalibration_dev_v1_2026-12-01/run.py')); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
A = R.A
P = np.load(os.path.join(V, '../ssl_position_recalibration_dev_v1_2026-12-01/processbench_PREDICTIONS.npz'), allow_pickle=False)
z = np.load(os.path.join(V, 'processbench_arm_scores.npz'), allow_pickle=False)
dev = np.load(os.path.join(V, '../ssl_feature_diagnostics_v1_2026-11-26/replay/processbench_dev.npz'), allow_pickle=False)
sub_of = dict(zip(dev['uids'], dev['sub']))
npair = len(P['child_uids'])
full = dict(off=P['pseudo_off'], n_pairs=npair, kerr=P['pseudo_kerr'], sub=np.array([sub_of[u] for u in P['pseudo_parent']]))
off = z['off']; n = len(off) - 1
def open_share(gap, s2, tau):
    return np.mean([bool((gap[a:b] & (s2[a:b] > tau)).any()) for a, b in zip(off[:-1], off[1:])])
parents = P['pseudo_parent'][:npair]; up, pinv = np.unique(parents, return_inverse=True)
members = [np.flatnonzero(pinv == k) for k in range(len(up))]
rng = np.random.default_rng(11)
for arm in ('original_recalibrated', 'step_position', 'step_and_token_position'):
    pg, ps = P[f'{arm}_pseudo_gap'], P[f'{arm}_pseudo_global']
    t0 = A.calibrate('processbench', pg, ps, full)['tau']
    shares = []
    for _ in range(200):
        ids = np.concatenate([members[k] for k in rng.integers(0, len(up), len(up))])
        q, rows = R.Phase.slice_pairs(full, ids)
        t = A.calibrate('processbench', pg[rows], ps[rows], q)['tau']
        shares.append(open_share(z[f'{arm}_gap'], z[f'{arm}_s2'], t))
    shares = np.array(shares)
    print(f'{arm:24s} all-pairs tau={t0:.3f} opens {open_share(z[f"{arm}_gap"], z[f"{arm}_s2"], t0):.3f} | '
          f'bootstrap opening share median {np.median(shares):.3f}, 90% range [{np.quantile(shares, .05):.3f}, {np.quantile(shares, .95):.3f}]')
