"""Do the frozen detector's step flags hit judge-labelled redundant steps? Joins stage-B judge labels (mask_s1, random_s1
items, the two runs with step-40 FLAGS_frozen.json) with per-step flags/G. Categories: first error, other error steps,
redundant (non-error), other. python flags_on_redundant.py (run from rl_p2_lite_v1/)"""
import json, glob, numpy as np
idm = json.load(open('judge_errtype_v1/private/ITEM_MAP.json'))
labs = {}
for f in glob.glob('judge_errtype_v1/main/labels/*/shard_*.jsonl'):
    for l in open(f, encoding='utf-8'):
        x = json.loads(l); labs[x['item_id']] = x
cat = {k: [] for k in ('first_error', 'error', 'redundant', 'other')}; G = {k: [] for k in cat}; used = 0
for src in ['mask_s1', 'random_s1']:
    F = json.load(open(f'recal40/main_{src}/FLAGS_frozen.json'))['answers']
    for iid, m in idm.items():
        if m['source'] != src or m['uid'] not in F: continue
        a, lab = F[m['uid']], labs[iid]
        assert a['n_steps_total'] == lab['n_steps']; used += 1
        fl, g = set(a['flagged']), dict(zip(a['kept'], a['G']))
        for i in a['kept']:
            k = 'first_error' if i == lab['first_error_step'] else 'error' if i in lab['error_steps'] else \
                'redundant' if i in lab['redundant_steps'] else 'other'
            cat[k].append(i in fl); G[k].append(g[i])
out = dict(answers=used, by_category={k: dict(steps=len(cat[k]), flagged=float(np.mean(cat[k])), mean_G=float(np.mean(G[k]))) for k in cat})
json.dump(out, open('judge_errtype_v1/FLAGS_ON_REDUNDANT.json', 'w'), indent=1); print(json.dumps(out, indent=1))
