"""Stage A step 2 (GPU): G rollouts per prompt from the policy (VPPO setting), parse steps, grade.
Writes (never overwrites):
  rollouts.jsonl        one row per rollout: uid, qid, k, problem, response, steps (or null), n_steps, pred
  answers.json          parsed rollouts only, in the telemetry driver format [{uid, question, steps, group}]
  evaluator_only/labels.json   {uid: {correct, gold, pred}}  -- read ONLY by metrics.py
  ROLLOUT_REPORT.json   counts, parse failures, grader, sampling params
python gen_rollouts.py --prompts P.jsonl --model Qwen/Qwen3-4B-Base --g 8 --out $W/rollouts"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vppo_common import BASE_TEMPLATE, split_steps, truncate_after_box, last_boxed, is_correct, grader_name

ap = argparse.ArgumentParser()
ap.add_argument('--prompts', required=True); ap.add_argument('--model', default='Qwen/Qwen3-4B-Base')
ap.add_argument('--g', type=int, default=8); ap.add_argument('--temperature', type=float, default=1.0)
ap.add_argument('--top-p', type=float, default=1.0); ap.add_argument('--max-new', type=int, default=4096)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=None)
ap.add_argument('--backend', choices=['hf', 'vllm'], default='hf'); ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
ap.add_argument('--out', required=True)
a = ap.parse_args()
assert 0 <= a.shard < a.nshards
os.makedirs(os.path.join(a.out, 'evaluator_only'), exist_ok=True)
for f in ('rollouts.jsonl', 'answers.json', 'evaluator_only/labels.json'):
    assert not os.path.exists(os.path.join(a.out, f)), f'refuse to overwrite {f}'
P = [json.loads(l) for l in open(a.prompts)][:a.limit]
P = [p for i, p in enumerate(P) if i % a.nshards == a.shard]   # prompt shards run as separate GPU jobs (merge_rollouts.py)
texts = [BASE_TEMPLATE.replace('{problem}', p['problem']) for p in P]   # not str.format: the template's boxed{your_answer}
t0 = time.time()
if a.backend == 'vllm':
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, seed=a.seed, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=0.85)
    sp = SamplingParams(n=a.g, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_new, seed=a.seed)
    outs = [[dict(text=c.text, finish=c.finish_reason) for c in o.outputs] for o in llm.generate(texts, sp)]
else:
    from hf_gen import generate
    outs = generate(a.model, texts, a.g, a.temperature, a.top_p, a.max_new, a.seed, a.batch)
rows, answers, labels = [], [], {}
n_unparsed = n_nobox = n_trunc = 0
for p, o in zip(P, outs):
    for k, c in enumerate(o):
        resp = truncate_after_box(c['text'])
        steps = split_steps(resp, prefilled_step1=True)
        pred = last_boxed(resp)
        uid = f"{p['qid']}_r{k}"
        n_unparsed += steps is None; n_nobox += pred is None; n_trunc += c['finish'] == 'length'
        rows.append(dict(uid=uid, qid=p['qid'], k=k, problem=p['problem'], response=resp, steps=steps,
                         n_steps=None if steps is None else len(steps), pred=pred, finish=c['finish']))
        labels[uid] = dict(correct=bool(is_correct(pred, p['gold'])), gold=p['gold'], pred=pred)
        if steps is not None:
            answers.append(dict(uid=uid, question=p['problem'], steps=steps, group=p['qid']))
with open(os.path.join(a.out, 'rollouts.jsonl'), 'x') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
json.dump(answers, open(os.path.join(a.out, 'answers.json'), 'x'))
json.dump(labels, open(os.path.join(a.out, 'evaluator_only/labels.json'), 'x'))
parsed = {x['uid'] for x in answers}
rep = dict(n_prompts=len(P), g=a.g, n_rollouts=len(rows), n_parsed=len(answers), n_unparsed=n_unparsed,
           n_no_box=n_nobox, n_length_truncated=n_trunc, grader=grader_name(),
           acc_all=sum(l['correct'] for l in labels.values()) / len(labels),
           n_wrong_parsed=sum(1 for u in parsed if not labels[u]['correct']),
           shard=a.shard, nshards=a.nshards, model=a.model, backend=a.backend, temperature=a.temperature, top_p=a.top_p, max_new=a.max_new, seed=a.seed,
           seconds=round(time.time() - t0, 1))
json.dump(rep, open(os.path.join(a.out, 'ROLLOUT_REPORT.json'), 'x'), indent=1)
print('ROLLOUT_REPORT', json.dumps(rep))
