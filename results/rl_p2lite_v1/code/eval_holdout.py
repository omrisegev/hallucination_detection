"""P2-lite primary evaluation: Average@8 on the 1000 held-out MATH lvl3-5 questions (never trained on), temperature
0.6, top_p 1.0, 4096 new tokens, VPPO base prompt, graded with reward.compute_score (Stage-A grader).
python eval_holdout.py MODEL_DIR HOLDOUT_PARQUET OUT_JSON [--n 8] [--seed 0]"""
import argparse, json, os, time
import numpy as np, pandas as pd
from vllm import LLM, SamplingParams
from reward import compute_score

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('data'); ap.add_argument('out')
ap.add_argument('--n', type=int, default=8); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--temperature', type=float, default=0.6); ap.add_argument('--max-new', type=int, default=4096)
ap.add_argument('--limit', type=int, default=0)   # smoke only; the primary metric uses all 1000
a = ap.parse_args()
assert not os.path.exists(a.out), a.out
df = pd.read_parquet(a.data)
if a.limit:
    df = df.iloc[:a.limit]
prompts = [p[0]['content'] for p in df['prompt']]
gold = [r['ground_truth'] for r in df['reward_model']]
qid = [e['qid'] for e in df['extra_info']]
t0 = time.time()
llm = LLM(model=a.model, dtype='bfloat16', gpu_memory_utilization=0.85, max_model_len=6144, seed=a.seed)
sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=1.0, max_tokens=a.max_new, seed=a.seed)
outs = llm.generate(prompts, sp)
per_q, lens = [], []
for o, g in zip(outs, gold):
    s = [compute_score('math_lvl3to5', c.text, g) for c in o.outputs]
    per_q.append(s); lens.extend(len(c.token_ids) for c in o.outputs)
acc = np.array(per_q)
rec = dict(model=a.model, n_questions=len(prompts), n=a.n, temperature=a.temperature, seed=a.seed,
           avg_at_n=float(acc.mean() * 100), pass_at_n=float((acc.max(1) > 0).mean() * 100),
           mean_tokens=float(np.mean(lens)), frac_max_len=float(np.mean(np.array(lens) >= a.max_new)),
           seconds=time.time() - t0, per_question=dict(zip(qid, acc.mean(1).tolist())))
json.dump(rec, open(a.out, 'x'), indent=1)
print('EVAL', json.dumps({k: v for k, v in rec.items() if k != 'per_question'}))
