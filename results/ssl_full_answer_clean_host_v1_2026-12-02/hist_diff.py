"""LABEL-FREE: why Step 530's historical full-answer path differs from the real dev scores (gate 5).
A.prefixes re-z-scores realized_z (column 11) over each 'prefix' (= the full answer here). The column is already a
per-answer z, so the change is float-level; this script measures it and its effect through the global RankGauss."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_full as F  # noqa: E402

out = {}
for bench in F.BENCHES:
    p = F.OUT / f'PAIRS_{bench}.npz'
    if not p.exists():
        continue
    real = F.real_dev(bench)
    P = F.npz(p)
    pr = F.pairs_ns(P)
    rows = np.concatenate([np.arange(real.off[j], real.off[j + 1]) for j in pr.pj])
    d = np.abs(P['hist_original'][:len(rows)] - real.score['original'][rows])
    raw = real.raw[:, 11].astype(np.float64)
    re = raw.copy()
    for a, b in zip(real.off[:-1], real.off[1:]):
        v = raw[a:b]; mu, sd = v.mean(), v.std()
        re[a:b] = (v - mu) / sd if sd > 1e-12 else 0.
    dz = np.abs(re - raw)
    ref = np.sort(raw)
    u, cnt = np.unique(raw, return_counts=True)
    tie = dict(zip(u.tolist(), cnt.tolist()))
    big = d > 1e-6
    out[bench] = dict(
        clean_rows=int(len(rows)), score_absdiff_quantiles=np.quantile(d, [.5, .9, .99, 1]).tolist(),
        share_rows_absdiff_gt_1e9=float((d > 1e-9).mean()), share_rows_absdiff_gt_1e6=float(big.mean()),
        share_rows_absdiff_gt_1e3=float((d > 1e-3).mean()),
        col11_restandardization_absdiff_max=float(dz.max()), col11_dtype=str(real.raw.dtype),
        col11_tie_block_size_of_rows_with_diff_gt_1e6=dict(zip(['median', 'max'], np.quantile(
            [tie[x] for x in raw[rows][big]], [.5, 1]).tolist())) if big.any() else None,
        col11_tie_block_size_all_rows_median=float(np.median([tie[x] for x in raw])))
    print(bench, json.dumps(out[bench]), flush=True)
(Path(__file__).parent / 'logs' / 'HIST_DIFF.json').write_text(json.dumps(out, indent=1))
