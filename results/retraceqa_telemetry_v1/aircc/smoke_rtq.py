"""Preflight smoke of one ReTraceQA reader (RC_RUNBOOK section 6). No labels are read.
The Socratic smoke (smoke_check_soc.py) compared with stored readouts; ReTraceQA has none, so this replaces S3 with
schema + finite-value checks, and keeps S1 (run complete, no failed row) and S2 (equal prefix parent vs child, with the
unchanged smoke_check.prefix_cmp and the same default tolerance 1e-4).
    python smoke_rtq.py --runs PREDIR --variants INPUTS_DIR --out SMOKE.json [--prefix-tol 1e-4]
PREDIR holds rtq_C (12 CR rows) and, when present, rtq_preC_V3 / rtq_V3 / rtq_preC_V4 / rtq_V4 (12 rows each).
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(os.environ["HD_ROOT"]) / "results/ssl_one_experiment_v1"))
from smoke_check import load_run, tok_values, prefix_cmp, RAWQ  # noqa: E402

KEYS = ('gen_token_ids', 'step_token_spans', 'token_entropies', 'token_spilled_energies', 'token_logsumexp', 'top_k_logprobs')


def schema(rows):
    bad = []
    for u, e in rows.items():
        try:
            miss = [k for k in KEYS if k not in e]
            assert not miss, f'missing {miss}'
            n = len(e['gen_token_ids'])
            for q in RAWQ:
                x = np.asarray(e[q], float); assert len(x) == n, f'{q} length {len(x)} != {n}'
                assert np.isfinite(x).all(), f'{q} not finite'
            tk = e['top_k_logprobs']; ids, lp = np.asarray(tk['ids']), np.asarray(tk['logprobs'], float)
            assert ids.shape == lp.shape and ids.shape[0] == n and ids.shape[1] == 50, f'top_k shape {ids.shape}'
            assert np.isfinite(lp).all(), 'top_k logprobs not finite'
            sp = e['step_token_spans']; assert len(sp) == len(e['steps']), 'spans != steps'
            assert all(0 <= a <= b <= n for a, b in sp), 'span outside tokens'
            V, _ = tok_values(e); assert np.isfinite(V).all(), 'channel values not finite'
        except Exception as ex:
            bad.append(dict(uid=u, error=repr(ex)[:200]))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--variants', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--prefix-tol', type=float, default=1e-4)
    a = ap.parse_args(); R = {'prefix_tol': a.prefix_tol}; ok = True; runs = {}
    for name in ('C', 'preC_V3', 'V3', 'preC_V4', 'V4'):
        d = Path(a.runs) / f'rtq_{name}'
        if not d.exists(): continue
        man, rows = load_run(d); runs[name] = rows
        bad = schema(rows)
        r = dict(status=man.get('status'), n_rows=man.get('n_rows'), failed=man.get('n_failed_rows'),
                 s_per_row=round(man['elapsed_sec'] / max(1, man['n_rows']), 2), max_input_tokens=man.get('max_input_tokens'),
                 schema_failures=bad[:3], n_schema_failures=len(bad))
        r['pass'] = r['status'] == 'COMPLETE' and r['failed'] == 0 and not bad; ok &= r['pass']; R[f'S1+schema {name}'] = r
    for V in ('V3', 'V4'):
        if V not in runs: continue
        side = {s['uid']: s for s in map(json.loads, open(Path(a.variants) / f'SIDECAR_{V}.jsonl')) if 'skip' not in s}
        par = runs[f'preC_{V}']; res = []
        for u, e in runs[V].items():
            s = side[u]; c = par.get(s['parent_uid'])
            if c is None: continue
            x = prefix_cmp(c, e, s['k'] - 1, a.prefix_tol)
            if x: res.append(dict(uid=u, k=s['k'], **x))
        p = bool(res) and all(x['pass'] for x in res); ok &= p
        R[f'S2 {V} equal prefix'] = dict(n_pairs=len(res), pass_=p, worst={q: max((x[q] for x in res), default=None) for q in RAWQ},
                                        channels_worst=max((x.get('channels_max_abs_diff') or 0 for x in res), default=None),
                                        failures=[x for x in res if not x['pass']][:3])
    R['ALL_STOP_RULES_PASS'] = bool(ok)
    json.dump(R, open(a.out, 'w'), indent=1, default=str)
    print(json.dumps(R, indent=1, default=str)[:4000])
    sys.exit(0 if ok else 4)


if __name__ == '__main__':
    main()
