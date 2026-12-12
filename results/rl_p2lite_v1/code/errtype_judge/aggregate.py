"""Error-type judge, stage B aggregation: join the blind labels with the private item map and summarise per source
and per arm (seeds pooled). Bootstrap over items within source (10,000) for arm differences.
python aggregate.py JUDGE_DIR OUT.json"""
import glob, json, os, sys
from collections import Counter, defaultdict
import numpy as np

D, OUT = sys.argv[1], sys.argv[2]
idmap = json.load(open(os.path.join(D, 'private', 'ITEM_MAP.json')))
items = {}
for f in glob.glob(os.path.join(D, 'main', 'packet', 'shards', '*.jsonl')):
    for l in open(f, encoding='utf-8'):
        x = json.loads(l); items[x['item_id']] = x
labs = {}
for f in glob.glob(os.path.join(D, 'main', 'labels', '*', 'shard_*.jsonl')):
    for l in open(f, encoding='utf-8'):
        x = json.loads(l); labs[x['item_id']] = x
assert set(labs) == set(items) == set(idmap), (len(labs), len(items), len(idmap))
TYPES = ['calculation', 'misread_problem', 'concept', 'logic', 'unjustified_claim', 'incomplete', 'final_answer', 'other', 'none']
rows = []
for iid, lab in labs.items():
    n = lab['n_steps']; src = idmap[iid]['source']
    rows.append(dict(src=src, arm=src.split('_')[0], n=n, red=len(lab['redundant_steps']), red_frac=len(lab['redundant_steps']) / n,
                     any_red=len(lab['redundant_steps']) > 0, circ=lab['circular_step'] >= 0, type=lab['first_error_type'],
                     first_rel=lab['first_error_step'] / max(1, n - 1) if lab['first_error_step'] >= 0 else None,
                     n_err=len(lab['error_steps']), self_corr=lab['self_corrected'], none=lab['first_error_step'] < 0))


def summ(rs):
    t = Counter(r['type'] for r in rs)
    fr = [r['first_rel'] for r in rs if r['first_rel'] is not None]
    return dict(n=len(rs), steps=float(np.mean([r['n'] for r in rs])), redundant_steps=float(np.mean([r['red'] for r in rs])),
                redundant_frac=float(np.mean([r['red_frac'] for r in rs])), any_redundant=float(np.mean([r['any_red'] for r in rs])),
                circular=float(np.mean([r['circ'] for r in rs])), errors_per_answer=float(np.mean([r['n_err'] for r in rs])),
                self_corrected=float(np.mean([r['self_corr'] for r in rs])), no_error_found=float(np.mean([r['none'] for r in rs])),
                first_error_rel_pos=float(np.mean(fr)) if fr else None, types={k: t[k] / len(rs) for k in TYPES if t[k]})


def boot(a, b, key, B=10000, seed=0):
    x = np.array([float(r[key]) for r in a]); y = np.array([float(r[key]) for r in b]); g = np.random.default_rng(seed)
    bs = x[g.integers(0, len(x), (B, len(x)))].mean(1) - y[g.integers(0, len(y), (B, len(y)))].mean(1)
    return dict(diff=float(x.mean() - y.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


by_src, by_arm = defaultdict(list), defaultdict(list)
for r in rows:
    by_src[r['src']].append(r); by_arm[r['arm']].append(r)
out = dict(by_source={k: summ(v) for k, v in sorted(by_src.items())}, by_arm={k: summ(v) for k, v in sorted(by_arm.items())},
           contrasts={})
for a, b in [('mask', 'random'), ('mask', 'grpo'), ('random', 'grpo'), ('grpo', 'base')]:
    out['contrasts'][f'{a} - {b}'] = {k: boot(by_arm[a], by_arm[b], k) for k in ('red_frac', 'any_red', 'circ', 'n_err', 'n')}
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps(out, indent=1))
