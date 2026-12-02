"""Freeze and drift check for SynCal-corrected-global-cp-v1.

  python freeze.py --write   once: applies recipe.py with PARAMS_<bench>.npz to the dev and test halves of both
                             benchmarks, asserts parity with Step 534's frozen predictions, writes FROZEN_CGCP.json
                             (refuses if it exists)
  python freeze.py           check: recomputes everything and exits 1 on any drift from FROZEN_CGCP.json

Parity (at --write, and on every check while Step 534's frozen files exist): GAP candidates, SynCal's flags, the
candidate's flags and the corrected-only flags are bitwise equal to results/ssl_corrected_global_score_v1_2026-12-01/
FROZEN_<bench>_<side>.npz. Scores agree to 1e-9 on test; on dev the frozen corrected score is the L-SML output, which
the linear map reproduces to a relative 1e-8. The count k and the threshold match FREEZE.json there.
Drift check: code hashes (recipe.py, audit.py, freeze.py, build_params.py; CRLF normalized to LF), parameter and
input hashes, flag hashes (exact), score hashes rounded to 1e-9, k, threshold and flagged units.
Reads no correctness field (audit.py; asserted).

Run:  .venv/bin/python -B results/syncal_cgcp_frozen_v1_2026-12-03/freeze.py [--write]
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

import recipe as F  # noqa: E402

OUT = HERE / 'FROZEN_CGCP.json'
STEP534 = ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01'
DIAG = ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26'
STEPS = DIAG / 'inputs/steps'
SPLIT = DIAG / 'inputs/metadata/SPLIT.json'
CODE = ('recipe.py', 'audit.py', 'freeze.py', 'build_params.py')
FLAG_KEYS = ('gap', 'syncal_frozen', 'corrected_global', 'corrected_global_change_point')
SCORE_KEYS = ('score_original', 'score_corrected')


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


def parity(bench, side, uids, p, out, params):
    """Compare with Step 534's frozen arrays and FREEZE.json; returns the maximum score differences."""
    path = STEP534 / f'FROZEN_{bench}_{side}.npz'
    meta = json.loads((STEP534 / 'FREEZE.json').read_text())['benchmarks'][bench]['sides'][side]
    assert file_sha(path) == meta['sha256'], f'{path.name} changed since Step 534'
    with np.load(path, allow_pickle=False) as z:
        frozen = {k: z[k] for k in z.files}
    assert np.array_equal(frozen['uids'].astype(str), uids) and np.array_equal(frozen['off'], p['off'])
    for key in FLAG_KEYS:
        assert np.array_equal(frozen[key].astype(bool), out[key]), f'{bench} {side} {key} differs from Step 534'
    diffs = {key: float(np.abs(frozen[key] - out[key]).max()) for key in SCORE_KEYS}
    rel = diffs['score_corrected'] / float(np.abs(frozen['score_corrected']).max())
    assert diffs['score_original'] < 1e-9, diffs
    assert (diffs['score_corrected'] < 1e-9) if side == 'test' else (rel < 1e-8), (diffs, rel)
    second = F.change_point_flags(out['syncal_frozen'], out['score_original'], params['tau'], p['off'])
    assert np.array_equal(second, frozen['syncal_change_point'].astype(bool)), 'change point on SynCal differs'
    assert out['k'] == meta['k'] == meta['units']['syncal_frozen']
    assert abs(out['tau_corrected'] - meta['thresholds']['corrected_global_change_point']) < 1e-9
    assert F.units(bench, out['corrected_global_change_point'], p['off']) == meta['units']['corrected_global_change_point']
    return dict(score_max_abs_diff=diffs, score_corrected_max_rel_diff=rel,
                tau_diff=abs(out['tau_corrected'] - meta['thresholds']['corrected_global_change_point']),
                checked=[*(f'{k} bitwise equal' for k in FLAG_KEYS), 'syncal_change_point bitwise equal (second arm)',
                         'k, threshold and flagged units equal FREEZE.json'])


def compute(check_parity):
    record = dict(benchmarks={})
    for bench in F.BENCHES:
        params_path = HERE / f'PARAMS_{bench}.npz'
        params = F.load_params(params_path)
        entry = dict(params_sha256=file_sha(params_path), sides={})
        for side in ('dev', 'test'):
            p, uids = side_pool(bench, side)
            out = F.apply(p, params)
            info = dict(n_answers=len(p['off']) - 1, n_steps=int(p['off'][-1]), k=out['k'],
                        tau_corrected=out['tau_corrected'], tie=out['transfer']['tie'],
                        units={key: F.units(bench, out[key], p['off']) for key in FLAG_KEYS[1:]},
                        flags_sha256={key: array_sha(out[key]) for key in FLAG_KEYS},
                        scores_sha256_1e9={key: array_sha(np.round(out[key], 9)) for key in SCORE_KEYS},
                        uids_sha256=array_sha(uids.astype('U')))
            if bench == 'processbench':
                info['prediction_sha256'] = array_sha(out['prediction'])
                info['opened'] = int((out['prediction'] >= 0).sum())
                info['first_flag_at_step0'] = int((out['prediction'] == 0).sum())
            if check_parity:
                info['parity_with_step534'] = parity(bench, side, uids, p, out, params)
            entry['sides'][side] = info
            print(bench, side, {k: info[k] for k in ('n_answers', 'k', 'tau_corrected', 'units')}, flush=True)
        record['benchmarks'][bench] = entry
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    if args.write:
        assert not OUT.exists(), 'FROZEN_CGCP.json exists: the recipe is frozen; run without --write to check it'
    available = all((STEP534 / f'FROZEN_{b}_{s}.npz').exists() for b in F.BENCHES for s in ('dev', 'test'))
    assert available or not args.write, "--write needs Step 534's frozen predictions for the parity check"
    record = compute(check_parity=available)
    record['code_sha256_lf'] = {name: file_sha(HERE / name, lf=True) for name in CODE}
    record['inputs_sha256'] = {str(path.relative_to(ROOT)): file_sha(path)
                               for path in (SPLIT, *[STEPS / f'STEPS_{b}_C.npz' for b in F.BENCHES])}
    record['params_json_sha256'] = file_sha(HERE / 'PARAMS.json')
    audit_record = audit.report(ROOT)
    assert not audit_record['label_files_opened'] and not audit_record['label_keys_read'], audit_record
    if args.write:
        frozen = dict(recipe_id=F.RECIPE_ID, frozen_on='2026-12-03',
                      decision="Omri, 2026-12-03: freeze corrected global + change point under a new id as the "
                               "confirmation candidate ('Yes, freeze it').",
                      source_arm='corrected_global_change_point of Step 534 (results/ssl_corrected_global_score_v1_2026-12-01)',
                      status='frozen development candidate; dev and test halves already inspected; not confirmed',
                      labels_read=False, npz_keys_read=audit_record['npz_keys_read'],
                      environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                      **record)
        with OUT.open('x', encoding='utf-8') as handle:
            json.dump(frozen, handle, indent=1, allow_nan=False)
            handle.write('\n')
        print('FROZEN_CGCP.json written: parity with Step 534 holds on both halves of both benchmarks')
        return 0
    frozen = json.loads(OUT.read_text())
    drift = []
    for key in ('code_sha256_lf', 'inputs_sha256', 'params_json_sha256'):
        if record[key] != frozen[key]:
            drift.append(key)
    for bench, entry in record['benchmarks'].items():
        ref = frozen['benchmarks'][bench]
        if entry['params_sha256'] != ref['params_sha256']:
            drift.append(f'{bench} params')
        for side, info in entry['sides'].items():
            want = ref['sides'][side]
            for key in ('n_answers', 'n_steps', 'k', 'units', 'flags_sha256', 'scores_sha256_1e9', 'uids_sha256',
                        'prediction_sha256', 'opened'):
                if info.get(key) != want.get(key):
                    drift.append(f'{bench} {side} {key}')
            if abs(info['tau_corrected'] - want['tau_corrected']) > 1e-12:
                drift.append(f'{bench} {side} tau_corrected')
    if drift:
        print('DRIFT:', drift)
        return 1
    print('No drift: code, parameters, inputs and every frozen output match FROZEN_CGCP.json'
          + ('' if available else " (Step 534's frozen files are absent, so parity was not re-checked)"))
    return 0


if __name__ == '__main__':
    sys.exit(main())
