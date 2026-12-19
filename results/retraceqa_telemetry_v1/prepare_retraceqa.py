"""S0 of the ReTraceQA telemetry run (plan: /mnt/project-files/retraceqa_aircc_plan_2026-12-19/PLAN.md, approved by Omri
2026-12-19 in the thread "Plan ReTraceQA telemetry run on AIRCC").

Input: the 4 HF parquet files of sapienzanlp/ReTraceQA at commit ef4e4174 (sha256 checked against SHA256SUMS below).
Outputs (--out; refuses to overwrite):
  answers.json          driver input, LABEL-FREE: uid, question (ReTraceQA query text), system (ReTraceQA system prompt),
                        steps, benchmark ('retraceqa'), subset, generator, group, side
  SPLIT.json            question-level 50/50 split, stratified by subset x generator (no label read), seed 20261219
  LABELS_SEALED.json    uid -> first-error index (-1 = none), error_class, gold answer. Evaluation only.
                        Do not read the test side before the recipe is frozen.
  PREPARE_REPORT.json   counts and gates
The question/system text equals the ReTraceQA generation and PRM context (src/inference/qwen_prm_inference.py,
config/inference/prm_benchmark.yaml @ SapienzaNLP/ReTraceQA 4183556b).
"""
import argparse, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SUBSETS = ('commonsenseqa', 'openbookqa', 'qasc', 'strategyqa')
SHA256 = {'commonsenseqa': '9add95d71390fceb9f94beda177f23b1ec6359aad2ea113a283e9d1094919345',
          'openbookqa': '526f0fd84ecc12e35be73b6ba088fd5dc959e96c6da1fe261f4f5ee2a137e114',
          'qasc': 'e09d19d52f6a8b4a8461657dfa69870750c3c056331aaa9d34f646aa13b1f7d2',
          'strategyqa': '62695319869402c3a6e9b63512a5e30dad762299ddb668453aaba5c6805800ff'}
HF_COMMIT = 'ef4e4174092e5b4cd905580381175a7801d6f25d'
MCQA_SYSTEM = ("You are an expert in commonsense question answering. You are given as input a question and a set of "
               "choices. First, provide the reasoning process to answer the question. Finally, provide your final answer.")
BOOL_SYSTEM = ("You are an expert in commonsense question answering. You are given as input a yes/no question. First, "
               "provide the reasoning process to answer the question. Finally, provide your final answer as 'yes' or 'no'.")
PARA = re.compile(r"<paragraph_(\d+)>\n(.*?)\n</paragraph_(\d+)>", re.S)
SEED = 20261219


def format_query(question, choices):
    return f"Question:\n{question}\n\nChoices:\n{choices}" if choices else f"Question:\n{question}"


REPAIRS = []


def parse_steps(model_output, key=None):
    """Steps in order. One HF row (qasc) lacks the opening <paragraph_0> tag: the text before '\n</paragraph_0>' is
    step 0. Any other irregularity stops the script."""
    m = list(PARA.finditer(model_output)); steps = [x.group(2) for x in m]; ids = [int(x.group(1)) for x in m]
    if ids and ids[0] == 1:
        head = re.match(r"(.*?)\n</paragraph_0>", model_output, re.S)
        if head and '<paragraph_' not in head.group(1):
            steps = [head.group(1)] + steps; ids = [0] + ids; REPAIRS.append(key)
    assert ids == list(range(len(ids))) and all(x.group(1) == x.group(3) for x in m), f'paragraph order {key}'
    return steps


def split_questions(keys, strata):
    """keys: list of question ids; strata: same order. First ceil(n/2) of a random order per stratum -> dev."""
    rng = np.random.default_rng(SEED); side = {}
    by = {}
    for k, s in zip(keys, strata): by.setdefault(s, []).append(k)
    for s in sorted(by):
        ks = sorted(by[s]); order = rng.permutation(len(ks)); n_dev = (len(ks) + 1) // 2
        for r, i in enumerate(order): side[ks[i]] = 'dev' if r < n_dev else 'test'
    return side


def write_new(path, obj):
    if path.exists(): sys.exit(f'REFUSING to overwrite {path}')
    tmp = path.with_name(path.name + '.tmp'); json.dump(obj, open(tmp, 'w'), indent=None); tmp.rename(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--hf-dir', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, labels, rep = [], {}, dict(hf_repo='sapienzanlp/ReTraceQA', hf_commit=HF_COMMIT, seed=SEED)
    for sub in SUBSETS:
        f = Path(a.hf_dir) / f'{sub}.parquet'
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        if h != SHA256[sub]: sys.exit(f'sha256 mismatch {f}: {h}')
        df = pd.read_parquet(f)
        for r in df.itertuples(index=False):
            choices = r.choices if isinstance(r.choices, str) and r.choices else None
            group = f'{sub}:{r.dataset_index}'
            steps = parse_steps(r.model_output, group)
            uid = 'rtq_' + hashlib.sha256(group.encode()).hexdigest()[:16]    # no label, no generator in the id
            rows.append(dict(uid=uid, question=format_query(r.question, choices),
                             system=MCQA_SYSTEM if choices else BOOL_SYSTEM, steps=steps, benchmark='retraceqa',
                             subset=sub, generator=r.model_name, group=group))
            fe = None if pd.isna(r.annotation) else int(r.annotation)          # 2 HF rows have no annotation
            labels[uid] = dict(first_error=fe, error_class=None if pd.isna(r.error_class) else r.error_class,
                               gold=str(r.answer))
    if len({r['uid'] for r in rows}) != len(rows) or len({r['group'] for r in rows}) != len(rows):
        sys.exit('duplicate uid/group: stop')
    side = split_questions([r['group'] for r in rows], [f"{r['subset']}|{r['generator']}" for r in rows])
    for r in rows: r['side'] = side[r['group']]
    rows.sort(key=lambda r: r['uid'])
    rep.update(n=len(rows), by_subset=dict(Counter(r['subset'] for r in rows)),
               by_generator=dict(Counter(r['generator'] for r in rows)), by_side=dict(Counter(r['side'] for r in rows)),
               steps_min=min(len(r['steps']) for r in rows), steps_max=max(len(r['steps']) for r in rows),
               empty_steps=sum(not s.strip() for r in rows for s in r['steps']), tag_repairs=REPAIRS,
               n_missing_annotation=sum(v['first_error'] is None for v in labels.values()))
    write_new(out / 'answers.json', rows)
    write_new(out / 'SPLIT.json', dict(seed=SEED, strata='subset|generator', group_side=side))
    write_new(out / 'LABELS_SEALED.json', dict(note='evaluation only; test side sealed until the recipe is frozen',
                                              labels=labels))
    write_new(out / 'PREPARE_REPORT.json', rep)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
