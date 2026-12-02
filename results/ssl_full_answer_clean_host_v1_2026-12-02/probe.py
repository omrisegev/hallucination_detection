"""LABEL-FREE probe before the protocol: empty steps and realized_z scale, answer-length strata, and which
telemetry differs before k in V4 children. Reads no correctness field."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('phase1_probe', ROOT / 'results/ssl_synthetic_readout_dev_v1_2026-11-27/phase1.py')
P1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(P1)
D, RA, A = P1.D, P1.RA, P1.A
out = {}
for bench in ('processbench', 'prmbench'):
    z = P1.features(bench)
    c = P1.pool_original(bench, z)
    split = json.loads((P1.REPLAY / 'dev_inputs/inputs/SPLIT.json').read_text())
    raw_c = D.readout(c)
    rec = dict(real=dict(answers=int(len(c.off) - 1), steps=int(c.off[-1]),
                         empty_steps=int((~c.nonempty.astype(bool)).sum()),
                         answers_with_empty=int(sum((~c.nonempty[a:b].astype(bool)).any() for a, b in zip(c.off[:-1], c.off[1:])))))
    sd11 = np.array([raw_c[a:b, 11].std() for a, b in zip(c.off[:-1], c.off[1:])])
    mu11 = np.array([raw_c[a:b, 11].mean() for a, b in zip(c.off[:-1], c.off[1:])])
    rec['real']['col11_answer_sd_q'] = np.quantile(sd11, [0, .05, .5, .95, 1]).round(6).tolist()
    rec['real']['col11_answer_mean_absmax'] = float(np.abs(mu11).max())
    n_real = np.diff(c.off)
    pairs_n, pairs_k, pairs_fam, pairs_sub = [], [], [], []
    v4diff = dict(steps_compared=0, steps_differing=0, by_offset={}, by_col={})
    for fam in ('V3', 'V4'):
        v = D.load_pool(P1.OLD / 'inputs', bench, fam, split)
        assert set(v.side) == {'dev'}
        v, dropped = RA.aligned(v, c); assert dropped == 0
        pj = RA.parent_index(v, c)
        raw_v = D.readout(v)
        rec[f'{fam}_empty_steps'] = int((~v.nonempty.astype(bool)).sum())
        for j in range(v.n):
            k = int(v.k[j])
            if k < 1:
                continue
            pairs_n.append(int(n_real[pj[j]])); pairs_k.append(k); pairs_fam.append(fam)
            pairs_sub.append(str(z['sub'][pj[j]]))
            if fam == 'V4':
                a, b = c.off[pj[j]], v.off[j]
                for t in range(k):
                    d = ~np.isclose(raw_c[a + t], raw_v[b + t], atol=1e-9, equal_nan=True)
                    d[11] = False
                    v4diff['steps_compared'] += 1
                    if d.any():
                        v4diff['steps_differing'] += 1
                        key = str(k - t)
                        v4diff['by_offset'][key] = v4diff['by_offset'].get(key, 0) + 1
                        for col in np.flatnonzero(d):
                            v4diff['by_col'][str(int(col))] = v4diff['by_col'].get(str(int(col)), 0) + 1
    n = np.array(pairs_n); k = np.array(pairs_k)
    rec['pairs'] = int(len(n))
    rec['pair_n_quantiles'] = np.quantile(n, [0, .1, .25, .5, .75, .9, 1]).tolist()
    rec['pair_k_quantiles'] = np.quantile(k, [0, .1, .25, .5, .75, .9, 1]).tolist()
    rec['pair_n_counts'] = {str(int(u)): int((n == u).sum()) for u in np.unique(n)}
    rec['unique_parents'] = int(len(set(zip(pairs_n, pairs_sub))) ) if False else None
    rec['sub_counts'] = {s: int((np.array(pairs_sub) == s).sum()) for s in sorted(set(pairs_sub))}
    rec['V4_before_k'] = v4diff
    out[bench] = rec
    print(bench, json.dumps(rec)[:2500], flush=True)
(HERE / 'logs' / 'PROBE.json').write_text(json.dumps(out, indent=1))
