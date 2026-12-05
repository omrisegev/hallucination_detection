"""VPPO first-error judge reference (Omri, 2026-12-05 21:37 UTC): packet v2 for the step-judge agents.
Items = every parsed rollout the verifier marks wrong + every verifier-correct parsed rollout of 50 random questions
(seed 20261205) that have >= 2 correct parsed rollouts. A second, independent packet holds a random 10% of the items
(seed 20261206) with fresh item ids, for a second Opus judge. Judges see only problem, reference final answer (gold) and
steps: no verifier verdict, no PRM/SynCal/MC output. The item map lives in private/ (outside both judge directories).
python make_judge_packet.py --rollouts DIR --prompts prompts.jsonl --tmpl TEMPLATE_DIR --out judge_v1"""
import argparse, hashlib, json, os, random, shutil
ap = argparse.ArgumentParser()
ap.add_argument('--rollouts', required=True); ap.add_argument('--prompts', required=True)
ap.add_argument('--tmpl', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n-correct-questions', type=int, default=50); ap.add_argument('--second-share', type=float, default=0.10)
ap.add_argument('--shard-size', type=int, default=25)
a = ap.parse_args()
SEED_Q, SEED_ORDER, SEED_2ND, SEED_ORDER2 = 20261205, 20261207, 20261206, 20261208
assert not os.path.exists(a.out), 'refuse to overwrite'
A = json.load(open(os.path.join(a.rollouts, 'answers.json')))
LAB = json.load(open(os.path.join(a.rollouts, 'evaluator_only', 'labels.json')))   # evaluator side: item selection only
GOLD = {json.loads(l)['qid']: json.loads(l) for l in open(a.prompts)}
wrong = [r for r in A if not LAB[r['uid']]['correct']]
corr_by_q = {}
for r in A:
    if LAB[r['uid']]['correct']:
        corr_by_q.setdefault(r['group'], []).append(r)
elig = sorted(q for q, v in corr_by_q.items() if len(v) >= 2)
qs = sorted(random.Random(SEED_Q).sample(elig, min(a.n_correct_questions, len(elig))))
correct = [r for q in qs for r in corr_by_q[q]]
items = wrong + correct
random.Random(SEED_ORDER).shuffle(items)
second = sorted(random.Random(SEED_2ND).sample(range(len(items)), round(a.second_share * len(items))))


def item(iid, r):
    return dict(item_id=iid, problem=r['question'], reference_final_answer=GOLD[r['group']]['gold'],
                steps=[dict(index=i, text=t) for i, t in enumerate(r['steps'])])


def write_packet(root, rows, prefix):
    pk = os.path.join(root, 'packet'); os.makedirs(os.path.join(pk, 'shards')); os.makedirs(os.path.join(root, 'labels'))
    for f in ('JUDGE_INSTRUCTIONS.md', 'check_labels.py', 'FORMAT_EXAMPLE_ITEM.json', 'FORMAT_EXAMPLE_LABELS.jsonl'):
        shutil.copy(os.path.join(a.tmpl, f), os.path.join(pk, f))
    shards, idmap = [], {}
    for k in range(0, len(rows), a.shard_size):
        name = f'shard_{k // a.shard_size:03d}.jsonl'
        lines = []
        for j, r in enumerate(rows[k:k + a.shard_size]):
            iid = f'{prefix}{k + j + 1:04d}'; idmap[iid] = r['uid']
            lines.append(json.dumps(item(iid, r), ensure_ascii=False))
        body = ('\n'.join(lines) + '\n').encode('utf-8')
        open(os.path.join(pk, 'shards', name), 'wb').write(body)
        shards.append(dict(shard=name, n_items=len(lines), sha256=hashlib.sha256(body).hexdigest()))
    json.dump(dict(packet_version='vppo-first-error-judge-packet-v2', shard_size=a.shard_size, n_items=len(rows),
                   n_shards=len(shards), shards=shards), open(os.path.join(pk, 'PACKET_MANIFEST.json'), 'w'), indent=1)
    return idmap, len(shards)


os.makedirs(os.path.join(a.out, 'private'))
m1, s1 = write_packet(os.path.join(a.out, 'main'), items, 'V')
rows2 = [items[i] for i in second]; random.Random(SEED_ORDER2).shuffle(rows2)
m2, s2 = write_packet(os.path.join(a.out, 'second'), rows2, 'W')
rep = dict(n_items=len(items), n_verifier_wrong=len(wrong), n_verifier_correct=len(correct),
           correct_questions=qs, n_eligible_correct_questions=len(elig), n_second=len(rows2),
           seeds=dict(correct_questions=SEED_Q, main_order=SEED_ORDER, second_sample=SEED_2ND, second_order=SEED_ORDER2),
           shards_main=s1, shards_second=s2, reference='gold final answer only (dataset has no solution column)')
json.dump(dict(main=m1, second=m2), open(os.path.join(a.out, 'private', 'ITEM_MAP.json'), 'x'), indent=0)
json.dump(rep, open(os.path.join(a.out, 'private', 'PACKET_REPORT.json'), 'x'), indent=1)
print('PACKET', json.dumps({k: v for k, v in rep.items() if k != 'correct_questions'}))
