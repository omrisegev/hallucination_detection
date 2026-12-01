"""Compare a STEPS table rebuilt from re-run raw telemetry with the original STEPS table (same bench/variant).
Checks: uids (set and order), offsets (steps per record), nonempty, ntok, and max abs diff of the 11 token-channel
stats (top10/mean/median/p90), the sorted top-48 token values, and the 5 step channels (realized_z, realized_drv, digits).
No labels are read.

    python steps_parity.py <original STEPS.npz> <rerun STEPS.npz> <out.json>
"""
import json, sys
import numpy as np


def main(a_p, b_p, out_p):
    A, B = np.load(a_p), np.load(b_p); r = {}
    ua, ub = A['uids'].astype(str), B['uids'].astype(str)
    r['records'] = [len(ua), len(ub)]; r['uids_same_order'] = bool(len(ua) == len(ub) and (ua == ub).all())
    r['uids_same_set'] = bool(set(ua) == set(ub))
    r['offsets_equal'] = bool(np.array_equal(A['offsets'], B['offsets'])); r['steps'] = [int(A['offsets'][-1]), int(B['offsets'][-1])]
    for k in ('nonempty', 'ntok', 'nchar'):
        r[f'{k}_equal'] = bool(A[k].shape == B[k].shape and np.array_equal(A[k], B[k]))
    if r['offsets_equal']:
        ne = A['nonempty'].astype(bool)
        def md(x, y):
            d = np.abs(x.astype(float) - y.astype(float)); both_nan = np.isnan(x) & np.isnan(y)
            nan_mismatch = int((np.isnan(x) ^ np.isnan(y)).sum()); d = d[~both_nan & ~np.isnan(d)]
            return dict(max=float(d.max()) if d.size else 0.0, nan_mismatch=nan_mismatch)
        tn = list(A['tok_names'].astype(str))
        r['stats_by_channel'] = {n: md(A['stats'][ne, j], B['stats'][ne, j]) for j, n in enumerate(tn)}
        r['top48'] = md(A['top'][ne], B['top'][ne])
        r['step5'] = {n: md(A['step5'][:, j], B['step5'][:, j]) for j, n in enumerate(A['step_names'].astype(str))}
        r['cs_top10'] = r['stats_by_channel']['chosen_surprisal']
        r['max_all'] = max([v['max'] for v in r['stats_by_channel'].values()] + [r['top48']['max']] +
                           [v['max'] for v in r['step5'].values()])
        r['nan_mismatch_all'] = sum([v['nan_mismatch'] for v in r['stats_by_channel'].values()] + [r['top48']['nan_mismatch']] +
                                    [v['nan_mismatch'] for v in r['step5'].values()])
    ok = r['uids_same_order'] and r['offsets_equal'] and r.get('nonempty_equal') and r.get('ntok_equal')
    r['structure'] = 'PASS' if ok else 'FAIL'
    json.dump(r, open(out_p, 'w'), indent=1)
    print(json.dumps({k: r[k] for k in ('records', 'steps', 'uids_same_order', 'offsets_equal', 'ntok_equal', 'structure') if k in r},),
          'max_all', r.get('max_all'), 'nan_mismatch', r.get('nan_mismatch_all'),
          'rz', r.get('step5', {}).get('realized_z'), 'rd', r.get('step5', {}).get('realized_drv'), 'cs', r.get('cs_top10'))


if __name__ == '__main__':
    main(*sys.argv[1:4])
