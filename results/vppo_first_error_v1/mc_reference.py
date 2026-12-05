"""Stage A reference (GPU, EVALUATOR SIDE: reads gold answers). Monte Carlo first error, Math-Shepherd
'hard' estimate: step j (0-based) is bad when none of M completions from the prefix steps[0..j] reaches
the gold answer. Reference first error = smallest bad j. Binary search over j in [0, K-1] (assumes
monotone: once bad, later prefixes stay bad); j = K-1 is bad by definition for a wrong answer.
Scope: wrong, parsed rollouts whose question has >= 1 correct rollout in its group ('solvable').
Others get status 'unsolvable' and are excluded from M1-M3 (counted in the report).
python mc_reference.py --rollouts $W/rollouts --model Qwen/Qwen3-4B-Base --m 8 --out $W/mc/MC_REFERENCE.json"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vppo_common import SYSTEM_PROMPT, truncate_after_box, last_boxed, is_correct

ap = argparse.ArgumentParser()
ap.add_argument('--rollouts', required=True); ap.add_argument('--model', default='Qwen/Qwen3-4B-Base')
ap.add_argument('--m', type=int, default=8); ap.add_argument('--temperature', type=float, default=1.0)
ap.add_argument('--max-new', type=int, default=2048); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--limit', type=int, default=None); ap.add_argument('--out', required=True)
ap.add_argument('--backend', choices=['hf', 'vllm'], default='hf'); ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
a = ap.parse_args()
assert 0 <= a.shard < a.nshards
assert not os.path.exists(a.out), 'refuse to overwrite'
A = {r['uid']: r for r in json.load(open(os.path.join(a.rollouts, 'answers.json')))}
L = json.load(open(os.path.join(a.rollouts, 'evaluator_only', 'labels.json')))
solvable = {}
for u, l in L.items():
    q = u.rsplit('_r', 1)[0]
    solvable[q] = solvable.get(q, False) or l['correct']
import hashlib
def in_shard(q):   # whole question groups per shard (deterministic), so shards run as separate GPU jobs
    return int(hashlib.md5(q.encode()).hexdigest(), 16) % a.nshards == a.shard
todo = [u for u in A if not L[u]['correct'] and in_shard(A[u]['group'])][:a.limit]
res = {u: dict(status='unsolvable') for u in todo if not solvable[A[u]['group']]}
# binary search state: lo = smallest index not yet known good, hi = known bad index
st = {u: [0, len(A[u]['steps']) - 1] for u in todo if u not in res}
if a.backend == 'vllm':
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, seed=a.seed, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=0.85)
    sp = SamplingParams(n=a.m, temperature=a.temperature, max_tokens=a.max_new, seed=a.seed)
    def gen(ps, rnd):
        return [[c.text for c in o.outputs] for o in llm.generate(ps, sp)]
else:
    from hf_gen import generate
    def gen(ps, rnd):
        return [[c['text'] for c in o] for o in
                generate(a.model, ps, a.m, a.temperature, 1.0, a.max_new, a.seed + 1000 * rnd, a.batch)]
def prefix(u, j):
    r = A[u]
    return (SYSTEM_PROMPT + '\n\nProblem: ' + r['question'] + '\n\nSolution:\n' + '\n'.join(r['steps'][:j + 1])
            + f'\nStep {j + 2}:')
t0, rounds, n_calls = time.time(), 0, 0
succ = {u: {} for u in st}
while True:
    act = [(u, (lo + hi) // 2) for u, (lo, hi) in st.items() if lo < hi]
    if not act:
        break
    rounds += 1
    outs = gen([prefix(u, j) for u, j in act], rounds)
    n_calls += len(act) * a.m
    for (u, j), o in zip(act, outs):
        k = 0
        for c in o:
            t = truncate_after_box(c)
            k += is_correct(last_boxed(t), L[u]['gold'])
        succ[u][j] = k
        if k > 0:
            st[u][0] = j + 1      # good prefix: first error is later
        else:
            st[u][1] = j          # bad prefix: first error is j or earlier
    print('round', rounds, 'active', len(act), round(time.time() - t0), 's', flush=True)
for u, (lo, hi) in st.items():
    res[u] = dict(status='ok', first_error=lo, n_steps=len(A[u]['steps']), successes=succ[u])
json.dump(dict(shard=a.shard, nshards=a.nshards, m=a.m, model=a.model, backend=a.backend, temperature=a.temperature, rounds=rounds, completions=n_calls,
               seconds=round(time.time() - t0, 1), ref=res), open(a.out, 'x'))
print('MC DONE', sum(r['status'] == 'ok' for r in res.values()), 'ok,',
      sum(r['status'] == 'unsolvable' for r in res.values()), 'unsolvable')
