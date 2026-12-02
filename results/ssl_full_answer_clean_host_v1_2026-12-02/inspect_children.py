"""LABEL-FREE inspection: do the V3/V4 child step exports cover the full answer (steps after k)?"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('phase1', ROOT / 'results/ssl_synthetic_readout_dev_v1_2026-11-27/phase1.py')
P1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(P1)
D, RA = P1.D, P1.RA
out = {}
for bench in ('processbench', 'prmbench'):
    z = P1.features(bench)
    c = P1.pool_original(bench, z)
    split = json.loads((P1.REPLAY / 'dev_inputs/inputs/SPLIT.json').read_text())
    nc = np.diff(c.off)
    rec = {}
    for fam in ('V3', 'V4'):
        v = D.load_pool(P1.OLD / 'inputs', bench, fam, split)
        assert set(v.side) == {'dev'}
        v, dropped = RA.aligned(v, c); assert dropped == 0
        pj = RA.parent_index(v, c)
        nv = np.diff(v.off); npar = nc[pj]; k = v.k.astype(int)
        keep = k >= 1
        raw_c, raw_v = D.readout(c), D.readout(v)
        same_before, same_after, diff_k = [], [], []
        cols = [j for j in range(16) if j != 11]          # realized_z is a per-answer z: compare it separately
        for j in np.flatnonzero(keep):
            a, b = c.off[pj[j]], v.off[j]; kk = k[j]; m = min(nv[j], npar[j])
            same_before.append(np.allclose(raw_c[a:a + kk][:, cols], raw_v[b:b + kk][:, cols], atol=1e-9, equal_nan=True))
            if m > kk + 1:
                same_after.append(np.allclose(raw_c[a + kk + 1:a + m][:, cols], raw_v[b + kk + 1:b + m][:, cols], atol=1e-9, equal_nan=True))
            diff_k.append(not np.allclose(raw_c[a + kk, cols], raw_v[b + kk, cols], atol=1e-9, equal_nan=True))
        rec[fam] = dict(children=int(v.n), with_k_ge_1=int(keep.sum()),
                        child_len_eq_parent=float(np.mean(nv[keep] == npar[keep])),
                        child_len_gt_k_plus_1=float(np.mean(nv[keep] > k[keep] + 1)),
                        child_len_minus_parent_q=np.quantile(nv[keep] - npar[keep], [0, .05, .5, .95, 1]).tolist(),
                        k_over_parent_len_median=float(np.median(k[keep] / np.maximum(npar[keep] - 1, 1))),
                        steps_after_k_parent_mean=float(np.mean(npar[keep] - k[keep] - 1)),
                        telemetry_equal_before_k=float(np.mean(same_before)),
                        telemetry_equal_after_k=float(np.mean(same_after)) if same_after else None,
                        n_pairs_with_steps_after_k=len(same_after),
                        telemetry_differs_at_k=float(np.mean(diff_k)))
    out[bench] = rec
    print(bench, json.dumps(rec, indent=1))
(Path(__file__).parent / 'logs').mkdir(exist_ok=True)
(Path(__file__).parent / 'logs' / 'INSPECT_CHILDREN.json').write_text(json.dumps(out, indent=1))
