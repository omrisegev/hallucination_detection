"""SynCal-corrected-simple-v1: one score, one threshold. Frozen alternative candidate (Omri, 2026-12-03).

The score G is the position-corrected global score of the frozen SynCal-corrected-global-cp-v1 recipe, with that
recipe's frozen dev-fitted parameters (results/syncal_cgcp_frozen_v1_2026-12-03, PARAMS_<bench>.npz):
    G = rankgauss(center_trio(raw, off, table), act, refs_corrected) @ weights_corrected
Each benchmark has one threshold TAU, chosen on synthetic prefix pairs only (calibrate.py; no labels).
  ProcessBench: flag every step with G > TAU; the prediction is the first flagged step (-1 = no flag).
  PRMBench:     flag a step when GAP (head 1, within-answer) selects it AND G > TAU.
No count borrowed from SynCal, no change point. Reads no correctness field.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CGCP = HERE.parent / 'syncal_cgcp_frozen_v1_2026-12-03'
sys.path.insert(0, str(CGCP))
import recipe as F  # noqa: E402  (the frozen CGCP recipe; hash checked below)

RECIPE_ID = 'SynCal-corrected-simple-v1'
BENCHES = F.BENCHES
TAU = {'processbench': 1.5396525250429214, 'prmbench': 1.856337043532685}


def _sha(path, lf=False):
    data = Path(path).read_bytes()
    return hashlib.sha256(data.replace(b'\r\n', b'\n') if lf else data).hexdigest()


def check_cgcp():
    """Refuse to run if the borrowed CGCP code or parameters drifted from their freeze record."""
    frozen = json.loads((CGCP / 'FROZEN_CGCP.json').read_text())
    assert _sha(CGCP / 'recipe.py', lf=True) == frozen['code_sha256_lf']['recipe.py'], 'CGCP recipe.py drifted'
    for bench in BENCHES:
        assert _sha(CGCP / f'PARAMS_{bench}.npz') == frozen['benchmarks'][bench]['params_sha256'], f'{bench} params drifted'


def load_params(bench):
    return F.load_params(CGCP / f'PARAMS_{bench}.npz')


def score_g(raw, act, off, params):
    return F.rankgauss(F.center_trio(raw, off, params['table']), act, params['refs_corrected']) @ params['weights_corrected']


def gap(raw, act, off, params):
    return F.gap_flags(F.r0_cols(raw, act, off) @ params['weights1'], off)


def rule(bench, g, gap_flags, tau):
    return (g > tau) if bench == 'processbench' else (gap_flags & (g > tau))


def apply(p, params):
    bench, off, act = p['bench'], p['off'], p['act']
    assert bench == params['bench']
    raw = F.readout(p)
    g = score_g(raw, act, off, params)
    gp = gap(raw, act, off, params)
    flags = rule(bench, g, gp, TAU[bench])
    out = dict(score=g, gap=gp, flags=flags)
    if bench == 'processbench':
        pred = F.first_flag(flags, off)
        out['prediction'] = np.where(pred >= 0, p['original_index'][off[:-1] + np.maximum(pred, 0)], -1)
    return out
