"""Evaluator-side only: the dataset's reference solution for each of the 300 sampled prompts (prompts.jsonl unchanged).
python save_reference_solutions.py --prompts $W/inputs/prompts.jsonl --out $W/inputs/evaluator_only/reference_solutions.json
Scorers never read evaluator_only/. Reports and exits 3 if the dataset has no solution column."""
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='axon-rl/MATH-lvl3to5-8k'); ap.add_argument('--split', default='train')
ap.add_argument('--prompts', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
from datasets import load_dataset
ds = load_dataset(a.dataset, split=a.split)
cols = ds.column_names
scol = next((c for c in ('solution', 'reference_solution', 'response', 'answer_solution') if c in cols), None)
print('columns', cols, '-> solution column', scol)
if scol is None:
    print('NO_SOLUTION_COLUMN'); sys.exit(3)
P = [json.loads(l) for l in open(a.prompts)]
out = {}
for p in P:
    r = ds[p['ds_index']]
    prob = r['problem'] if 'problem' in cols else None
    out[p['qid']] = dict(ds_index=p['ds_index'], solution=r[scol], problem_matches=(prob is None or str(prob) == p['problem']))
assert all(v['problem_matches'] for v in out.values()), 'dataset row does not match prompts.jsonl'
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(dict(dataset=a.dataset, split=a.split, column=scol, n=len(out), solutions=out), open(a.out, 'x'), indent=1)
print('wrote', len(out), '->', a.out)
