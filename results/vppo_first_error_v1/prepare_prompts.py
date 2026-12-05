"""Stage A step 1 (login node, has internet): sample N prompts from VPPO's training set.
python prepare_prompts.py --n 300 --seed 0 --out $W/inputs/prompts.jsonl
Dataset: axon-rl/MATH-lvl3to5-8k (VPPO footnote). Columns are auto-detected and reported."""
import argparse, json, random, sys
sys.path.insert(0, __import__('os').path.dirname(__file__))
from vppo_common import last_boxed

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='axon-rl/MATH-lvl3to5-8k'); ap.add_argument('--split', default='train')
ap.add_argument('--n', type=int, default=300); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
from datasets import load_dataset
ds = load_dataset(a.dataset, split=a.split)
cols = ds.column_names
pcol = next(c for c in ('problem', 'question', 'prompt') if c in cols)
acol = next((c for c in ('answer', 'gt_answer', 'ground_truth', 'final_answer') if c in cols), None)
scol = 'solution' if 'solution' in cols else None
print('columns', cols, '-> problem', pcol, 'answer', acol, 'solution', scol)
idx = list(range(len(ds))); random.Random(a.seed).shuffle(idx)
rows = []
for i in idx:
    r = ds[i]
    prob = r[pcol]
    if isinstance(prob, list):          # chat-format prompt
        prob = next(m['content'] for m in prob if m.get('role') == 'user')
    gold = r[acol] if acol else last_boxed(r[scol])
    if isinstance(gold, dict):
        gold = gold.get('ground_truth') or gold.get('answer')
    if isinstance(gold, list):          # axon-rl/MATH-lvl3to5-8k: answer is a one-element list of strings
        assert len(gold) == 1, (i, gold)
        gold = gold[0]
    if gold is None or str(gold).strip() == '':
        continue
    rows.append(dict(qid=f'q{i}', ds_index=i, problem=str(prob), gold=str(gold)))
    if len(rows) == a.n:
        break
assert len(rows) == a.n, len(rows)
with open(a.out, 'x') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
print('wrote', len(rows), 'prompts of', len(ds), '->', a.out)
