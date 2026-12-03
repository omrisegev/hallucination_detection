"""Freeze and drift check for SynCal-corrected-simple-v1.

  python freeze.py --write   once: applies simple.py to the dev and test halves of both benchmarks (no labels),
                             asserts the dev units found during development (ProcessBench 1148 opened answers, PRMBench
                             5819 flagged steps), writes FROZEN_SIMPLE.json (refuses if it exists)
  python freeze.py           check: recomputes everything and exits 1 on any drift from FROZEN_SIMPLE.json
Drift check: code hashes (this folder and the borrowed CGCP recipe.py; CRLF normalized), CGCP parameter hashes, input
hashes, CALIBRATION.json hash, flag and prediction hashes (exact), score hashes rounded to 1e-9, units.

Run:  .venv/bin/python -B results/syncal_simple_frozen_v1_2026-12-03/freeze.py [--write]
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import audit  # noqa: E402

audit.install()
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import simple as S  # noqa: E402

F = S.F
OUT = HERE / 'FROZEN_SIMPLE.json'
DIAG = ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26'
STEPS = DIAG / 'inputs/steps'
SPLIT = DIAG / 'inputs/metadata/SPLIT.json'
CODE = ('simple.py', 'calibrate.py', 'freeze.py', 'audit.py')
DEV_UNITS = {'processbench': 1148, 'prmbench': 5819}


def file_sha(path, lf=False):
    data = Path(path).read_bytes()
    return hashlib.sha256(data.replace(b'\r\n', b'\n') if lf else data).hexdigest()


def array_sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def side_pool(bench, side):
    split = json.loads(SPLIT.read_text())[bench]
    with np.load(STEPS / f'STEPS_{bench}_C.npz', allow_pickle=False) as s:
        uids, offsets, nonempty = s['uids'].astype(str), s['offsets'], s['nonempty']
        stats, step5, act = s['stats'], s['step5'], s['digit_active']
    answers = np.array([split[u][1] == side for u in uids])
    return F.pool(bench, offsets, nonempty, stats, step5, act, answers), uids[answers]


def compute():
    record = dict(benchmarks={})
    for bench in S.BENCHES:
        params = S.load_params(bench)
        entry = dict(tau=S.TAU[bench], sides={})
        for side in ('dev', 'test'):
            p, uids = side_pool(bench, side)
            out = S.apply(p, params)
            info = dict(n_answers=len(p['off']) - 1, n_steps=int(p['off'][-1]),
                        units=F.units(bench, out['flags'], p['off']),
                        flags_sha256=array_sha(out['flags']), gap_sha256=array_sha(out['gap']),
                        score_sha256_1e9=array_sha(np.round(out['score'], 9)), uids_sha256=array_sha(uids.astype('U')))
            if bench == 'processbench':
                info['prediction_sha256'] = array_sha(out['prediction'])
                info['opened'] = int((out['prediction'] >= 0).sum())
                info['first_flag_at_step0'] = int((out['prediction'] == 0).sum())
            entry['sides'][side] = info
            print(bench, side, {k: info[k] for k in ('n_answers', 'n_steps', 'units')}, flush=True)
        assert entry['sides']['dev']['units'] == DEV_UNITS[bench], (bench, entry['sides']['dev']['units'])
        record['benchmarks'][bench] = entry
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    if args.write:
        assert not OUT.exists(), 'FROZEN_SIMPLE.json exists: the recipe is frozen; run without --write to check it'
    S.check_cgcp()
    record = compute()
    record['code_sha256_lf'] = {name: file_sha(HERE / name, lf=True) for name in CODE}
    record['code_sha256_lf']['../syncal_cgcp_frozen_v1_2026-12-03/recipe.py'] = file_sha(S.CGCP / 'recipe.py', lf=True)
    record['params_sha256'] = {b: file_sha(S.CGCP / f'PARAMS_{b}.npz') for b in S.BENCHES}
    record['calibration_sha256'] = file_sha(HERE / 'CALIBRATION.json')
    record['inputs_sha256'] = {str(path.relative_to(ROOT)): file_sha(path)
                               for path in (SPLIT, *[STEPS / f'STEPS_{b}_C.npz' for b in S.BENCHES])}
    audit_record = audit.report(ROOT)
    assert not audit_record['label_files_opened'] and not audit_record['label_keys_read'], audit_record
    if args.write:
        frozen = dict(recipe_id=S.RECIPE_ID, frozen_on='2026-12-03',
                      decision="Omri, 2026-12-03: freeze the one-score-one-threshold rule as an alternative candidate "
                               "('כן, תקפיא אותה כמועמד חלופי').",
                      status='frozen alternative development candidate; selected among about 10 variants on the '
                             'already-read dev half; test half not scored with labels; not confirmed',
                      labels_read=False, npz_keys_read=audit_record['npz_keys_read'],
                      environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                      **record)
        with OUT.open('x', encoding='utf-8') as handle:
            json.dump(frozen, handle, indent=1, allow_nan=False)
            handle.write('\n')
        print('FROZEN_SIMPLE.json written')
        return 0
    frozen = json.loads(OUT.read_text())
    drift = [k for k in ('code_sha256_lf', 'params_sha256', 'calibration_sha256', 'inputs_sha256')
             if record[k] != frozen[k]]
    for bench, entry in record['benchmarks'].items():
        ref = frozen['benchmarks'][bench]
        if entry['tau'] != ref['tau']:
            drift.append(f'{bench} tau')
        for side, info in entry['sides'].items():
            for key, value in info.items():
                if ref['sides'][side].get(key) != value:
                    drift.append(f'{bench} {side} {key}')
    if drift:
        print('DRIFT:', drift)
        return 1
    print('No drift: code, parameters, calibration, inputs and every frozen output match FROZEN_SIMPLE.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
