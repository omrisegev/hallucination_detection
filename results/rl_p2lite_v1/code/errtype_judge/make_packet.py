"""Error-type judge, stage B (Omri 2026-12-09 "א וב"): blind packet v3 of WRONG answers (Stage-A grader) to the 300
calibration questions, 100 random per source: base model (Stage A) and the five step-40 policies. Items from all sources
are shuffled together; judges see only problem, reference final answer and steps (no source, no flags, no verdict).
The item -> (source, uid) map is written to private/ outside the judge directory.
python make_packet.py --prompts prompts.jsonl --tmpl template --out DIR name=ROLLOUT_DIR [...]"""
import argparse, hashlib, json, os, random, shutil
ap = argparse.ArgumentParser()
ap.add_argument('--prompts', required=True); ap.add_argument('--tmpl', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=100); ap.add_argument('--shard-size', type=int, default=25)
ap.add_argument('sources', nargs='+')
a = ap.parse_args()
assert not os.path.exists(a.out), 'refuse to overwrite'
SEED_SAMPLE, SEED_ORDER = 20261209, 20261210
GOLD = {json.loads(l)['qid']: json.loads(l)['gold'] for l in open(a.prompts)}
items, counts = [], {}
for k, spec in enumerate(a.sources):
    name, d = spec.split('=', 1)
    A = json.load(open(os.path.join(d, 'answers.json')))
    LAB = json.load(open(os.path.join(d, 'evaluator_only', 'labels.json')))   # item selection only
    wrong = sorted((r for r in A if not LAB[r['uid']]['correct']), key=lambda r: r['uid'])
    pick = random.Random(SEED_SAMPLE + k).sample(wrong, min(a.n, len(wrong)))
    counts[name] = dict(wrong=len(wrong), sampled=len(pick))
    items += [dict(source=name, **r) for r in pick]
random.Random(SEED_ORDER).shuffle(items)
pk = os.path.join(a.out, 'main', 'packet'); os.makedirs(os.path.join(pk, 'shards')); os.makedirs(os.path.join(a.out, 'main', 'labels'))
os.makedirs(os.path.join(a.out, 'private'))
for f in ('JUDGE_INSTRUCTIONS.md', 'check_labels.py', 'FORMAT_EXAMPLE_ITEM.json', 'FORMAT_EXAMPLE_LABELS.jsonl'):
    shutil.copy(os.path.join(a.tmpl, f), os.path.join(pk, f))
shards, idmap = [], {}
for s in range(0, len(items), a.shard_size):
    name = f'shard_{s // a.shard_size:03d}.jsonl'; lines = []
    for j, r in enumerate(items[s:s + a.shard_size]):
        iid = f'E{s + j + 1:04d}'; idmap[iid] = dict(source=r['source'], uid=r['uid'])
        lines.append(json.dumps(dict(item_id=iid, problem=r['question'], reference_final_answer=GOLD[r['group']],
                                     steps=[dict(index=i, text=t) for i, t in enumerate(r['steps'])]), ensure_ascii=False))
    body = ('\n'.join(lines) + '\n').encode('utf-8')
    open(os.path.join(pk, 'shards', name), 'wb').write(body)
    shards.append(dict(shard=name, n_items=len(lines), sha256=hashlib.sha256(body).hexdigest()))
json.dump(dict(packet_version='p2lite-errtype-judge-packet-v3', shard_size=a.shard_size, n_items=len(items),
               n_shards=len(shards), shards=shards), open(os.path.join(pk, 'PACKET_MANIFEST.json'), 'w'), indent=1)
json.dump(idmap, open(os.path.join(a.out, 'private', 'ITEM_MAP.json'), 'x'), indent=0)
json.dump(dict(counts=counts, seeds=dict(sample=SEED_SAMPLE, order=SEED_ORDER), n_items=len(items), n_shards=len(shards)),
          open(os.path.join(a.out, 'private', 'PACKET_REPORT.json'), 'x'), indent=1)
print('PACKET', counts, len(items), 'items', len(shards), 'shards')
