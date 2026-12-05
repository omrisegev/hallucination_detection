"""VPPO telemetry fix 1 (Omri, 2026-12-05 21:37 UTC): drop parents whose C row overflowed the 4096-token context of
Qwen2.5-Math-7B-Instruct, and their V3/V4 rows, before the telemetry runs. Originals are kept as *.pre_ctxdrop.
python drop_ctx_overflow.py TELEMETRY_INPUTS_DIR C_ANSWERS_JSON UID [UID ...]
Writes inputs/answers_C.json (C without the dropped uids), filtered pb_V3/V4_answers.json and SIDECAR_*_V3/V4.jsonl
(the dropped parents' lines become skip='scorer_context_overflow'), and CTX_DROP.json."""
import json, os, sys
d, c_path, drop = sys.argv[1], sys.argv[2], set(sys.argv[3:])
J = lambda f: os.path.join(d, f)
assert not os.path.exists(J('CTX_DROP.json')), 'already applied'
C = json.load(open(c_path)); assert drop <= {r['uid'] for r in C}
json.dump([r for r in C if r['uid'] not in drop], open(J('answers_C.json'), 'x'))
rep = dict(dropped=sorted(drop), reason='C row longer than the 4096-token context of Qwen2.5-Math-7B-Instruct (driver failure context_overflow)',
           approved='Omri 2026-12-05 21:37 UTC', c_rows_before=len(C), c_rows_after=len(C) - len(drop))
for V in ('V3', 'V4'):
    a = f'pb_{V}_answers.json'; rows = json.load(open(J(a)))
    os.rename(J(a), J(a + '.pre_ctxdrop'))
    keep = [r for r in rows if r['source_id'] not in drop]
    json.dump(keep, open(J(a), 'x'))
    for sc in (f'SIDECAR_vppo_{V}.jsonl', f'SIDECAR_processbench_{V}.jsonl'):
        L = [json.loads(l) for l in open(J(sc))]
        os.rename(J(sc), J(sc + '.pre_ctxdrop'))
        for s in L:
            if s['parent_uid'] in drop and 'skip' not in s:
                s = {k: s[k] for k in ('uid', 'parent_uid', 'variant', 'group', 'side')} | dict(skip='scorer_context_overflow')
            open(J(sc), 'a').write(json.dumps(s) + '\n')
    pre = json.load(open(J(f'pb_preC_{V}_answers.json')))
    assert not drop & {r['uid'] for r in pre}, f'{V} preflight rows contain a dropped uid'
    rep[V] = dict(rows_before=len(rows), rows_after=len(keep))
json.dump(rep, open(J('CTX_DROP.json'), 'x'), indent=1)
print('CTX_DROP', json.dumps(rep))
