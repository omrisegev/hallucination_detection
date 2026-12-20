"""Stage 0 (CPU): candidate set from frozen SynCal G, prefix list, generation input JSONL (no labels), report.
Usage: python stage0.py   (run from this directory; needs G_syncal_pbdev.npz from export_syncal_g.py)"""
import json, sys, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
from spectral_utils.data_loaders import _extract_boxed
from datasets import load_dataset

GOLD = Path('C:/Users/omris/TAU/hd_collection_data/crop_ares_v1/gold/processbench.json')
TAU = 1.5396525250429214

z = np.load(HERE / 'G_syncal_pbdev.npz')
uids, off, G, oi = z['uids'].astype(str), z['off'], z['G'], z['original_index']
assert float(z['tau']) == TAU

ds = {}
for sp in ['gsm8k', 'math', 'olympiadbench', 'omnimath']:
    for r in load_dataset('Qwen/ProcessBench', split=sp):
        ds[r['id']] = r
gold = {g['uid']: g for g in json.load(open(GOLD))}

rows, rep_rows = [], []
n_cand, n_pref, n_fallback, recall_hits, n_wrong, n_boxed, n_tok_est = [], 0, 0, 0, 0, 0, 0
for i, u in enumerate(uids):
    r = ds[u]; m = len(r['steps'])
    g = G[off[i]:off[i + 1]]
    assert len(g) == m and np.array_equal(oi[off[i]:off[i + 1]], np.arange(m)), u
    cand = [int(c) for c in np.flatnonzero(g > TAU)]
    fb = len(cand) == 0
    if fb:
        cand = [int(np.argmax(g))]
    n_fallback += fb
    ts = sorted({0} | {t for c in cand for t in (c, c + 1) if t <= m - 1})   # P_t = question + steps[:t]; q(m) := 1, not generated; P_0 for every answer (A3: q(0) is reported)
    a_orig = _extract_boxed('\n\n'.join(r['steps']))
    n_boxed += a_orig is not None
    rows.append(dict(uid=u, subset=u.split('-')[0], generator=r['generator'], problem=r['problem'], steps=r['steps'],
                     candidates=cand, t_list=ts, a_orig=a_orig))
    # labels: descriptive only, never written to the generation input
    gl = gold[u]
    corr, inc = gl['correct'], gl['include']
    fe = next((k for k in range(m) if inc[k] and not corr[k]), -1)
    assert fe == r['label'], (u, fe, r['label'])
    if fe >= 0:
        n_wrong += 1; recall_hits += fe in cand
    n_cand.append(len(cand)); n_pref += len(ts)
    rep_rows.append(dict(uid=u, m=m, n_cand=len(cand), n_t=len(ts), fallback=fb, first_error=fe))

n_cand = np.array(n_cand)
with open(HERE / 'gen_input_pbdev.jsonl', 'w', encoding='utf-8') as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')

by_sub = {}
for row, rr in zip(rows, rep_rows):
    s = by_sub.setdefault(row['subset'], dict(n=0, wrong=0, hit=0, cand=0, pref=0, boxed=0))
    s['n'] += 1; s['cand'] += rr['n_cand']; s['pref'] += rr['n_t']; s['boxed'] += row['a_orig'] is not None
    if rr['first_error'] >= 0:
        s['wrong'] += 1; s['hit'] += rr['first_error'] in row['candidates']
rep = dict(n_answers=len(rows), n_wrong=n_wrong, total_candidates=int(n_cand.sum()),
           cand_per_answer=dict(mean=float(n_cand.mean()), median=float(np.median(n_cand)), max=int(n_cand.max())),
           fallback_answers=n_fallback, distinct_prefixes=n_pref,
           stage1_recall=recall_hits / n_wrong, recall_hits=recall_hits,
           a_orig_rate=n_boxed / len(rows), by_subset=by_sub, n_steps_total=int(off[-1]))
json.dump(rep, open(HERE / 'STAGE0_REPORT.json', 'w'), indent=1)
print(json.dumps(rep, indent=1))
