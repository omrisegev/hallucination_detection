"""Smoke gate (PREREG pre-run sanity): a_orig >= 95%, boxed in continuations >= 90%, truncation <= 10% (PREREG A4).
  python smoke_check.py shard_0.pkl [...]  -> prints JSON, exit 1 on FAIL"""
import json, pickle, sys
a_orig, gen = {}, {}
for p in sys.argv[1:]:
    st = pickle.load(open(p, 'rb')); a_orig.update(st['a_orig']); gen.update(st['gen'])
conts = [c for g in gen.values() for c in g.get('conts', [])]
n_fail = sum('failure' in g for g in gen.values())
r = dict(answers=len(a_orig), a_orig_rate=sum(v['a_orig'] is not None for v in a_orig.values()) / max(len(a_orig), 1),
         a_orig_reader=sum(v['source'] == 'reader' for v in a_orig.values()),
         prefixes=len(gen), prefix_failures=n_fail, continuations=len(conts),
         boxed_rate=sum(c['a_hat'] is not None for c in conts) / max(len(conts), 1),
         truncation_rate=sum(c['finish_reason'] == 'length' for c in conts) / max(len(conts), 1),
         mean_tokens=sum(len(c['token_ids']) for c in conts) / max(len(conts), 1))
r['PASS'] = r['a_orig_rate'] >= 0.95 and r['boxed_rate'] >= 0.90 and r['truncation_rate'] <= 0.10
print(json.dumps(r, indent=1))
sys.exit(0 if r['PASS'] else 1)
