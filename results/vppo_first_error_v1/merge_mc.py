"""Merge the shard outputs of mc_reference.py (--shard i --nshards n) into one MC_REFERENCE.json.
python merge_mc.py --out MC_REFERENCE.json shard_0.json ... shard_{n-1}.json"""
import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('parts', nargs='+')
a = ap.parse_args()
assert not os.path.exists(a.out), 'refuse to overwrite'
P = [json.load(open(p)) for p in a.parts]
n = P[0]['nshards']
assert sorted(p['shard'] for p in P) == list(range(n)) and all(p['nshards'] == n for p in P), 'need every shard once'
for k in ('m', 'model', 'backend', 'temperature'):
    assert len({p[k] for p in P}) == 1, k
ref = {}
for p in P:
    assert not set(ref) & set(p['ref']), 'a uid in two shards'
    ref.update(p['ref'])
out = dict(m=P[0]['m'], model=P[0]['model'], backend=P[0]['backend'], temperature=P[0]['temperature'], nshards=n,
           rounds=max(p['rounds'] for p in P), completions=sum(p['completions'] for p in P),
           seconds_per_shard=[p['seconds'] for p in sorted(P, key=lambda p: p['shard'])], ref=ref)
json.dump(out, open(a.out, 'x'))
print('MERGED', len(ref), 'rows;', sum(r['status'] == 'ok' for r in ref.values()), 'ok')
