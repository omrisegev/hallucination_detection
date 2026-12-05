"""Merge the prompt shards of gen_rollouts.py (--shard i --nshards n) into one rollouts folder, in prompt order.
python merge_rollouts.py --prompts prompts.jsonl --out $W/rollouts SHARD_DIR_0 ... SHARD_DIR_{n-1}
Writes rollouts.jsonl, answers.json, evaluator_only/labels.json, ROLLOUT_REPORT.json (never overwrites)."""
import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument('--prompts', required=True); ap.add_argument('--out', required=True)
ap.add_argument('parts', nargs='+')
a = ap.parse_args()
os.makedirs(os.path.join(a.out, 'evaluator_only'), exist_ok=True)
for f in ('rollouts.jsonl', 'answers.json', 'evaluator_only/labels.json', 'ROLLOUT_REPORT.json'):
    assert not os.path.exists(os.path.join(a.out, f)), f'refuse to overwrite {f}'
reps = [json.load(open(os.path.join(d, 'ROLLOUT_REPORT.json'))) for d in a.parts]
n = reps[0]['nshards']
assert sorted(r['shard'] for r in reps) == list(range(n)) and all(r['nshards'] == n for r in reps), 'need every shard once'
for k in ('g', 'model', 'backend', 'temperature', 'top_p', 'max_new', 'seed', 'grader'):
    assert len({r[k] for r in reps}) == 1, k
order = {json.loads(l)['qid']: i for i, l in enumerate(open(a.prompts))}
rows, answers, labels = [], [], {}
for d in a.parts:
    rows += [json.loads(l) for l in open(os.path.join(d, 'rollouts.jsonl'))]
    answers += json.load(open(os.path.join(d, 'answers.json')))
    lab = json.load(open(os.path.join(d, 'evaluator_only', 'labels.json')))
    assert not set(lab) & set(labels), 'a uid in two shards'
    labels.update(lab)
key = lambda r: (order[r['uid'].rsplit('_r', 1)[0]], int(r['uid'].rsplit('_r', 1)[1]))
rows.sort(key=key); answers.sort(key=key)
assert len(rows) == len(labels) == sum(r['n_rollouts'] for r in reps)
with open(os.path.join(a.out, 'rollouts.jsonl'), 'x') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
json.dump(answers, open(os.path.join(a.out, 'answers.json'), 'x'))
json.dump(labels, open(os.path.join(a.out, 'evaluator_only', 'labels.json'), 'x'))
parsed = {x['uid'] for x in answers}
rep = dict(n_prompts=sum(r['n_prompts'] for r in reps), g=reps[0]['g'], n_rollouts=len(rows), n_parsed=len(answers),
           n_unparsed=sum(r['n_unparsed'] for r in reps), n_no_box=sum(r['n_no_box'] for r in reps),
           n_length_truncated=sum(r['n_length_truncated'] for r in reps), grader=reps[0]['grader'],
           acc_all=sum(l['correct'] for l in labels.values()) / len(labels),
           n_wrong_parsed=sum(1 for u in parsed if not labels[u]['correct']),
           **{k: reps[0][k] for k in ('model', 'backend', 'temperature', 'top_p', 'max_new', 'seed')},
           nshards=n, seconds_per_shard=[r['seconds'] for r in sorted(reps, key=lambda r: r['shard'])])
json.dump(rep, open(os.path.join(a.out, 'ROLLOUT_REPORT.json'), 'x'), indent=1)
print('ROLLOUT_REPORT', json.dumps(rep))
