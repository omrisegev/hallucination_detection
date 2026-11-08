"""Labelled diagnostic (never selects anything): C4.U's estimated error prevalence vs the true error share of the
included evaluated steps, per external cell. python diag.py -> DIAG.json"""
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402
import rr_common as C  # noqa: E402
E, K, M = C.E, C.K, C.M
R = json.loads((HERE / 'RESULTS.json').read_text())['cells']
out = {}
for b in ('prmbench', 'socratic', 'hard2verify'):
    for p in M.PRMS:
        c = E.load(b, p); s, ev = K.eval_rows(c, b); m = s & c.keep.astype(bool); key = f'{b}|{p}|R1'
        o = R[key]['methods']
        out[key] = dict(true_error_share_included_eval=float(c.err[m].mean()), c4u_prevalence_estimate=R[key]['info']['prevalence'],
                        flags_over_errors={k: o[k]['flags_over_errors'] for k in o}, TPR={k: o[k]['TPR'] for k in o},
                        TNR={k: o[k]['TNR'] for k in o}, n_included_eval_steps=int(m.sum()))
        print(key, round(out[key]['true_error_share_included_eval'], 3), round(out[key]['c4u_prevalence_estimate'], 3))
(HERE / 'DIAG.json').write_text(json.dumps(dict(note='labelled diagnostic; the prevalence estimate covers all scored steps of the cell, '
                                                'the true share only included evaluated steps', cells=out), indent=1))
