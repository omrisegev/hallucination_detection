"""Inputs vs algorithm, for the advisor email (2026-11-08): which part of the change from the Oct 22 fusion to GSP
comes from how the signals are fed in, and which from the weights.

2 x 2 per cell (PRMBench / Socratic / Hard2Verify x 4 PRMs), every ranking read out with the same GAP count:
  inputs   Oct 22  = [PRM within-answer z, 16 telemetry channels within-answer z]
           now     = R1 = [PRM within-answer z, raw PRM probability, telemetry rank->normal over the dataset then
                     within-answer z]
  weights  old     = L-SML eigenvector weights (S8.fit, free grouping, as AUTO)
           papers  = GSP: Parisi 2014 within groups, Jaffe 2015 across groups (frozen c4u, unchanged)
Plus the Oct 22 fusion actually sent (CHAIN_N16, PRM group placed by hand) where the cell stores it.
No recipe change, CPU, stored data. Parity: 'old inputs, old weights' = COUNT_ABLATION AUTO+GAP and
'new inputs, papers' = COUNT_ABLATION 'GSP rank + GAP'.

  COLLECTION_DATA=/Users/osegev/Desktop/hd_collection_data python split_ablation.py   -> SPLIT_ABLATION.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'c4u_external_v1'))
import run as X  # noqa: E402

E, S8, FU = X.E, X.S8, X.FU
CA = json.loads((HERE / 'COUNT_ABLATION.json').read_text())['cells']


def gap_row(c, ans_eval, wk, s):
    d = dict(score=s, F=S8.gap_flags(c, s), native=False)
    o = X.row_metrics(c, ans_eval, d, X.stats(c, ans_eval, wk, d))
    return dict(official=o['official'], within_auc=o['within_auc'])


out, checks = {}, []
for bench, prm in X.CELLS:
    key = f'{bench}|{prm}|R1'
    c, ans_eval, Xm, ab, wk = X.load_cell(bench, prm, gates=False)
    zp = Xm[:, 0]
    X0 = np.column_stack([zp, E.channels(c, 'N16')])
    rows = {}
    if 'CHAIN_N16' in c.arms:
        rows['Oct 22 fusion (PRM group by hand)'] = gap_row(c, ans_eval, wk, c.arms['CHAIN_N16'])
    rows['old inputs, old weights'] = gap_row(c, ans_eval, wk, S8.fit(X0, anchor=zp)[0])
    try:
        rows['old inputs, papers weights'] = gap_row(c, ans_eval, wk, FU.c4u(c, X0, {})['rank'])
    except Exception as e:  # noqa: BLE001  (RecipeFailure: fewer than 3 groups)
        rows['old inputs, papers weights'] = dict(failed=str(e))
    rows['new inputs, old weights'] = gap_row(c, ans_eval, wk, S8.fit(Xm, anchor=zp)[0])
    rows['new inputs, papers weights (GSP)'] = gap_row(c, ans_eval, wk, FU.c4u(c, Xm, ab)['rank'])
    ref = CA[key]
    for a, b in (('old inputs, old weights', 'AUTO+GAP'), ('new inputs, papers weights (GSP)', 'GSP rank + GAP')):
        for m in ('official', 'within_auc'):
            d_ = abs(rows[a][m] - ref[b][m]); checks.append((f'{key} {a} {m}', d_))
            assert d_ < 1e-9, (key, a, m, rows[a][m], ref[b][m])
    out[key] = rows
    print(key, {k: (round(v['official'], 2), round(v['within_auc'], 3)) if 'official' in v else v
                for k, v in rows.items()}, flush=True)

(HERE / 'SPLIT_ABLATION.json').write_text(json.dumps(dict(cells=out, parity=[dict(check=a, diff=b) for a, b in checks]),
                                                      indent=1))
print('parity checks', len(checks), 'max diff', max(d for _, d in checks))
