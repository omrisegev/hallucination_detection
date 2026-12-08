"""P2-lite data (login node): axon-rl/MATH-lvl3to5-8k (VPPO's RL set). Hold out 1000 questions (seed 20261206) for the
primary evaluation; the 300 Stage-A questions stay in the training split (their rollouts fitted the frozen detector,
label-free). Prompt = vppo_common.BASE_TEMPLATE (rendered verbatim through a pass-through chat template).
python prepare_data.py OUTDIR STAGE_A_PROMPTS_JSONL"""
import json, os, random, sys
import pandas as pd
from datasets import load_dataset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vppo_common import BASE_TEMPLATE

out, stage_a = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
ds = load_dataset('axon-rl/MATH-lvl3to5-8k', split='train')
sa = {json.loads(l)['ds_index'] for l in open(stage_a)}
rows = []
for i in range(len(ds)):
    r = ds[i]
    prob = r['problem'] if 'problem' in r else r['question']
    if isinstance(prob, list):
        prob = next(m['content'] for m in prob if m.get('role') == 'user')
    gold = r['answer']
    if isinstance(gold, list):
        assert len(gold) == 1, (i, gold); gold = gold[0]
    if gold is None or str(gold).strip() == '':
        continue
    rows.append(dict(i=i, problem=str(prob), gold=str(gold)))
cand = [r['i'] for r in rows if r['i'] not in sa]
random.Random(20261206).shuffle(cand)
hold = set(cand[:1000])
def rec(r, split):
    return dict(data_source='math_lvl3to5', prompt=[dict(role='user', content=BASE_TEMPLATE.replace('{problem}', r['problem']))],
                ability='math', reward_model=dict(style='rule', ground_truth=r['gold']),
                extra_info=dict(qid=f"q{r['i']}", split=split))
train = [rec(r, 'train') for r in rows if r['i'] not in hold]
test = [rec(r, 'holdout') for r in rows if r['i'] in hold]
pd.DataFrame(train).to_parquet(os.path.join(out, 'train.parquet'))
pd.DataFrame(test).to_parquet(os.path.join(out, 'holdout.parquet'))
rep = dict(dataset='axon-rl/MATH-lvl3to5-8k', n_rows=len(ds), n_usable=len(rows), n_train=len(train), n_holdout=len(test),
           holdout_seed=20261206, stage_a_in_train=len(sa & {r['i'] for r in rows}), holdout_qids=sorted(f'q{i}' for i in hold))
json.dump(rep, open(os.path.join(out, 'DATA_REPORT.json'), 'w'), indent=1)
print({k: v for k, v in rep.items() if k != 'holdout_qids'})
