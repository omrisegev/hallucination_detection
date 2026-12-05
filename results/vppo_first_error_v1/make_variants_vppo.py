"""VPPO first-error Stage A step 3: V3/V4 synthetic variants of the VPPO rollouts for SynCal's calibration.

Uses make_v3 / make_v4 of results/ssl_one_experiment_v1/make_variants_v34.py unchanged (ProcessBench-type seed stream).
Every parsed rollout is a 'dev' parent; its group is its question id (qid), so V4 donors are other rollouts of the
same question. No label is read (answers.json carries uid, question, steps, group only).

Outputs (--out, nothing existing is overwritten):
  pb_V3_answers.json, pb_V4_answers.json       driver inputs [{uid, question, steps, benchmark, source_id}]
  pb_preC_V3_answers.json, pb_preC_V4_answers.json   C rows of the parents of the first 12 variant rows
  SIDECAR_vppo_V3.jsonl, SIDECAR_vppo_V4.jsonl one line per parent (built or skip): uid, parent_uid, k (1-based), ...
  VARIANTS_VPPO_REPORT.json

python make_variants_vppo.py --answers $W/rollouts/answers.json --ssl-one $HD_ROOT/results/ssl_one_experiment_v1 --out DIR
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--answers', required=True)
ap.add_argument('--ssl-one', required=True, help='folder holding make_variants_v34.py and make_variants.py')
ap.add_argument('--out', required=True)
a = ap.parse_args()
sys.path.insert(0, a.ssl_one)
import make_variants_v34 as V34  # noqa: E402

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
src = json.load(open(a.answers))
assert len({r['uid'] for r in src}) == len(src), 'duplicate uid'
assert all(set(r) >= {'uid', 'question', 'steps', 'group'} for r in src)
L = [dict(uid=r['uid'], steps=list(r['steps']), group=str(r['group']), side='dev', subset='vppo', generator=None)
     for r in src]
dev = set(range(len(L)))
rep = dict(source=str(a.answers), n_parents=len(L), n_groups=len({x['group'] for x in L}), seed=V34.SEED,
           logic='make_variants_v34.make_v3 / make_v4, bench=processbench seed stream, group = qid, all parents dev')
v3 = V34.make_v3(L, 'processbench', dev)
v4, used = V34.make_v4(L, 'processbench', dev)
for V, Dd in (('V3', v3), ('V4', v4)):
    rows, lines, pre = [], [], []
    for i in sorted(dev):
        d, p = Dd[i], L[i]
        line = dict(uid=f"{p['uid']}__{V.lower()}", parent_uid=p['uid'], variant=V, group=p['group'], side='dev')
        if 'skip' in d:
            line['skip'] = d['skip']
            lines.append(line)
            continue
        line.update({k: v for k, v in d.items() if k != 'steps'})
        lines.append(line)
        if len(pre) < V34.N_PRE:
            pre.append(i)
        rows.append(dict(uid=line['uid'], question=src[i]['question'], steps=d['steps'], benchmark='vppo',
                         source_id=p['uid']))
    V34.write_new(out / f'pb_{V}_answers.json', lambda f: json.dump(rows, open(f, 'w')))
    V34.write_new(out / f'pb_preC_{V}_answers.json', lambda f: json.dump([src[i] for i in pre], open(f, 'w')))
    V34.write_new(out / f'SIDECAR_vppo_{V}.jsonl',
                  lambda f: open(f, 'w').write(''.join(json.dumps(s) + '\n' for s in lines)))
    built = [s for s in lines if 'skip' not in s]
    info = dict(rows=len(built), share_built=round(len(built) / max(1, len(dev)), 4),
                skipped=dict(Counter(s['skip'] for s in lines if 'skip' in s)),
                k_rel_mean=float(np.mean([s['rel_parent'] for s in built])) if built else None)
    if V == 'V4':
        info['relax_level'] = dict(Counter(s['relax_level'] for s in built))
        info['donor_reuse'] = dict(Counter(int(u) for u in used.values()))
    rep[V] = info
    print(V, json.dumps(info), flush=True)
V34.write_new(out / 'VARIANTS_VPPO_REPORT.json', lambda f: json.dump(rep, open(f, 'w'), indent=1))
print('DONE', out)
