"""Tables (CSV + markdown) from out/RESULTS.json plus the competitors' published numbers.   python build.py"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; O = HERE / 'out'
R = json.loads((O / 'RESULTS.json').read_text())
WT = Path('/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe')
SOC = json.loads((WT / 'results/family_tail_external_v1/LITERATURE_CONTEXT.json').read_text())['socratic']
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PL = {'qwen_prm_7b': 'Qwen2.5-Math-PRM-7B', 'qwen_prm_72b': 'Qwen2.5-Math-PRM-72B', 'pure_prm': 'PURE-PRM-7B', 'rlhflow_prm': 'RLHFlow-PRM-Mistral-8B'}
METHODS = ['C10', 'C13', 'AUTO+GAP', 'TELE16+GAP', 'PRM native', 'PRM+GAP']
ACC = {'C10': 'ours, label-free (fusion + count)', 'C13': 'ours, label-free (fusion + count)',
       'AUTO+GAP': 'ours historical, label-free', 'TELE16+GAP': 'ours historical, label-free (telemetry only)',
       'PRM native': 'PRM trained by its authors; native 0.5 rule', 'PRM+GAP': 'PRM + our label-free GAP rule'}
T7 = ['Overall', 'NR', 'NCL', 'Simplicity', 'ES', 'SC', 'DC', 'CI', 'Soundness', 'PS', 'DR', 'MS', 'Sensitivity']
SOC_CATS = [(d['abbreviation'], d['pattern']) for d in SOC['categories']]
PATTERNS = ['Transformation', 'Decomposition', 'Regather', 'Deduction', 'Integration', 'Verification']


def W(name, rows):
    with open(O / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def f2(x):
    return '' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.2f}'


# ------------------------------------------------------------------ published numbers (not reproduced)
PUB_T7 = [  # (row, backbone, access, source, values in T7 order; None = not reported in the repo's records)
    ('Qwen2.5-Math-PRM-7B (paper baseline)', 'Qwen2.5-Math-PRM-7B', 'trained PRM, native threshold',
     'PRMBench T3 = PRISM T7 baseline', [65.5, 49.1, 55.0, 52.1, 71.7, 67.4, 66.3, 78.5, 71.0, 57.7, 69.1, 99.7, 75.5]),
    ('PRISM 132k Curriculum-4', 'Qwen2.5-Math-PRM-7B re-trained', 'supervised re-training (PRM800K pairs)',
     'PRISM arXiv 2606.09078v1 T7', [68.0, 53.5, 66.0, 59.7, 73.8, 67.5, 67.1, 75.6, 71.0, 62.4, 70.1, 98.7, 77.1]),
    ('PRISM 132k Curriculum-3', 'Qwen2.5-Math-PRM-7B re-trained', 'supervised re-training (PRM800K pairs)',
     'PRISM arXiv 2606.09078v1 T7', [68.0, 52.3, 63.7, 58.0, 73.9, 68.5, 67.4, 77.4, 71.8, 61.1, 70.6, 99.3, 77.0]),
    ('R-PRM-7B-DPO', 'Qwen2.5-Math-7B-Instruct (new generative PRM)', 'SFT+DPO on PRM800K-filtered critiques; ~10 generations/step',
     'R-PRM EMNLP 2025 T2 (only these cells recorded in repo)', [66.8, 52.2, 58.2, 55.2, None, None, None, None, 71.2, 61.2, None, None, 76.6]),
]
PUB_OVERALL = [
    ('Qwen2.5-Math-PRM-7B', 65.5, 'trained PRM', 'PRMBench T3'), ('Qwen2.5-Math-PRM-72B', 68.2, 'trained PRM', 'PRMBench T3'),
    ('PURE-PRM-7B', 65.3, 'trained PRM', 'PRMBench T3'), ('RLHFlow-PRM-Mistral-8B', 54.4, 'trained PRM', 'PRMBench T3'),
    ('PRISM (re-trained Qwen-PRM-7B)', 68.0, 'supervised re-training', 'PRISM T2'),
    ('PathFinder-PRM-7B', 67.7, 'trained PRM', 'PathFinder T1'), ('R-PRM-7B-DPO', 66.8, 'trained generative PRM, ~10 samples/step', 'R-PRM T2'),
    ('ActPRM-X', 66.7, 'trained PRM', 'ActPRM T2'), ('Gemini-2.0-thinking-exp-1219', 68.8, 'prompted critic', 'PRMBench T3'),
    ('o1-mini (394-sample subset)', 68.8, 'prompted critic', 'PRMBench T3'), ('GPT-4o', 66.8, 'prompted critic', 'PRMBench T3'),
    ('Human (450 instances)', 83.8, 'human', 'PRMBench T3')]

rows = []
for prm in PRMS:
    r = R[f'prmbench|{prm}|R1']['methods']
    for m in METHODS:
        o = r[m]; cat = o['cat']
        rows.append(dict(source='ours (computed)', prm=PL[prm], row=m, access=ACC[m], Overall=o['prmscore'],
                         **{k: cat[k] for k in T7[1:]}, within_auc=o['within_auc'], pooled_auroc=o['pooled_auroc']))
for nm, bb, acc, src, v in PUB_T7:
    rows.append(dict(source=f'published: {src}', prm=bb, row=nm, access=acc, **dict(zip(T7, v)), within_auc=None, pooled_auroc=None))
W('PRMBENCH_PRMSCORE_CATEGORIES.csv', rows)

# PRISM Table 2 rates (deployed rule) + matched-TPR reading
rows2 = []
for prm in PRMS:
    cellr = R[f'prmbench|{prm}|R1']; r = cellr['methods']
    mt = {x['arm']: x for x in cellr['proto']['PRISM_matched']}
    amap = {'C10': 'C10', 'C13': 'C13', 'AUTO+GAP': 'AUTO', 'TELE16+GAP': 'TELE_N16'}
    for m in METHODS:
        o = r[m]; a = amap.get(m); x = mt.get(a) if a else (mt.get('PRM_Q80_PROB') or mt.get('PRM_Q80') if m == 'PRM+GAP' else None)
        rows2.append(dict(source='ours (computed)', prm=PL[prm], row=m, FPR=o['FPR'], FNR=o['FNR'], Precision=o['Precision'], TPR=o['TPR'],
                          TNR=o['TNR'], PRMScore=o['prmscore'], matchedTPR87_FPR=x['matchedTPR_FPR'] if x else None,
                          matchedTPR87_PRMScore=x['matchedTPR_PRMScore'] if x else None))
rows2 += [dict(source='published: PRISM T2', prm='Qwen2.5-Math-PRM-7B', row='Baseline (Qwen-PRM-7B)', FPR=69.34, FNR=4.27, Precision=89.40, TPR=95.36, TNR=30.66, PRMScore=65.50, matchedTPR87_FPR=None, matchedTPR87_PRMScore=None),
          dict(source='published: PRISM T2', prm='Qwen2.5-Math-PRM-7B re-trained', row='PRISM', FPR=47.13, FNR=12.69, Precision=91.93, TPR=87.30, TNR=52.86, PRMScore=68.00, matchedTPR87_FPR=47.13, matchedTPR87_PRMScore=68.00)]
W('PRISM_T2_RATES.csv', rows2)

# contrasts (paired bootstrap, 2000 draws, source-grouped)
rows3 = []
for key, cr in R.items():
    b, prm, rep = key.split('|')
    for pair, v in cr['boot'].items():
        rows3.append(dict(benchmark=b, prm=PL[prm], contrast=pair, scope='overall PRMScore', delta=v['official']['delta'],
                          ci_low=v['official']['ci'][0], ci_high=v['official']['ci'][1]))
        rows3.append(dict(benchmark=b, prm=PL[prm], contrast=pair, scope='within-answer AUC', delta=v['auc']['delta'],
                          ci_low=v['auc']['ci'][0], ci_high=v['auc']['ci'][1]))
        for k, d in v['cat'].items():
            rows3.append(dict(benchmark=b, prm=PL[prm], contrast=pair, scope=f'category {k}', delta=d['delta'], ci_low=d['ci'][0], ci_high=d['ci'][1]))
W('CONTRASTS_BOOTSTRAP.csv', rows3)

# Socratic subtypes + patterns
SPUB = {r['model']: r for r in SOC['rows']}
srows = []
for prm in PRMS:
    r = R[f'socratic|{prm}|R0']['methods']
    for m in METHODS:
        o = r[m]; cat = o['cat']
        srows.append(dict(source='ours (computed)', model=PL[prm], row=m, access=ACC[m], Overall=o['prmscore'], within_auc=o['within_auc'],
                          **{a: cat[a] for a, _ in SOC_CATS}, **{f'{p} (mean of subtypes)': cat[f'{p} (mean)'] for p in PATTERNS},
                          **{f'{p} (pooled)': cat[f'{p} (pooled)'] for p in PATTERNS}))
for mdl, pr in SPUB.items():
    cp = pr['category_prmscore']
    srows.append(dict(source='published: Socratic-PRMBench arXiv 2505.23474v1 T3', model=mdl, row='paper', access=pr['method_type'],
                      Overall=pr['prmscore'], within_auc=None, **{a: cp[a] for a, _ in SOC_CATS},
                      **{f'{p} (mean of subtypes)': float(np.mean([cp[a] for a, pp in SOC_CATS if pp == p])) for p in PATTERNS},
                      **{f'{p} (pooled)': None for p in PATTERNS}))
W('SOCRATIC_PRMSCORE_SUBTYPES.csv', srows)

# other protocols (PRMBench)
prow = []
for prm in PRMS:
    P = R[f'prmbench|{prm}|R1']['proto']
    nm = {'PRM_native': 'PRM native', 'C10': 'C10', 'C13': 'C13', 'AUTO': 'AUTO', 'TELE_N16': 'TELE16', 'PRM_Q80_PROB': 'PRM', 'PRM_Q80': 'PRM'}
    for x in P['ARES']:
        prow.append(dict(protocol='ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100)', prm=PL[prm], row=nm[x['arm']], value=x['macro_f1_oof'], extra=f"fold sd {x['macro_f1_fold_sd']:.2f}"))
    for x in P['CROP']:
        prow.append(dict(protocol='CROP: pooled step AUROC (5000-trace subset, 10 seeds)', prm=PL[prm], row=nm[x['arm']], value=x['auroc'], extra=''))
        prow.append(dict(protocol='CROP: prefix kept % at alpha=.05 (label-calibrated lambda)', prm=PL[prm], row=nm[x['arm']], value=x['kept_alpha05'], extra=f"sd {x['kept_sd']:.2f}; risk {x['risk_alpha05']:.2f}%"))
    for x in P['SLIDER']:
        prow.append(dict(protocol='SLIDER: redundancy class, accuracy with class-balanced LR threshold', prm=PL[prm], row=nm[x['arm']], value=x['acc_balanced_threshold'], extra=f"bal acc {x['bal_acc_LR']:.2f}; AUROC {x['auroc']:.3f}"))
        prow.append(dict(protocol='SLIDER: redundancy class, balanced accuracy of the deployed label-free flags', prm=PL[prm], row=nm[x['arm']], value=x['labelfree_bal_acc'], extra=f"plain acc {x['labelfree_acc']:.2f}"))
PUBP = [('ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100)', 'GPT-4o-mini entailment', 'ARES (published T1)', 64.0),
        ('ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100)', 'Qwen3-4B entailment', 'ARES (published T1)', 63.6),
        ('ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100)', 'Qwen2.5-Math-PRM-7B', 'PRM alone (published A7, unknown subset)', 74.9),
        ('ARES readout: 5-fold CV label-tuned global threshold, Macro-F1 (0-100)', 'Qwen2.5-Math-PRM-7B', 'ARES on PRM (published A7)', 73.6),
        ('CROP: pooled step AUROC (5000-trace subset, 10 seeds)', 'Qwen2.5-Math-PRM-7B + Llama-3.1-8B', 'Trace+PRM LR (published T6)', .8336),
        ('CROP: pooled step AUROC (5000-trace subset, 10 seeds)', 'Qwen2.5-Math-PRM-7B', 'Direct PRM (published T6)', .8010),
        ('CROP: prefix kept % at alpha=.05 (label-calibrated lambda)', 'Qwen2.5-Math-PRM-7B + Llama-3.1-8B', 'Trace+PRM LR (published T6)', 21.8),
        ('CROP: prefix kept % at alpha=.05 (label-calibrated lambda)', 'Qwen2.5-Math-PRM-7B', 'Direct PRM (published T6, fixed grid)', 4.8),
        ('SLIDER: redundancy class, accuracy with class-balanced LR threshold', 'MiniLM + GPT-4o-mini variants', 'Step-RRI (published Fig. 7)', 61.91),
        ('SLIDER: redundancy class, accuracy with class-balanced LR threshold', 'MiniLM', 'Cosine (published Fig. 7)', 51.60)]
for proto, bb, rown, v in PUBP:
    prow.append(dict(protocol=proto, prm=f'published: {bb}', row=rown, value=v, extra='not reproduced; subset/backbone may differ'))
W('OTHER_PROTOCOLS_PRMBENCH.csv', prow)
W('PUBLISHED_OVERALL_PRMBENCH.csv', [dict(row=a, PRMScore=b, access=c, source=d) for a, b, c, d in PUB_OVERALL])

# ------------------------------------------------------------------ markdown
md = ['# Our methods in the competitors\' own metrics (computed 2026-11-06, scratch, development data)', '',
      'Ours = computed here from stored scores (C10/C13 reproduce orientation_c10 C10_0 / group_gap_vote GV exactly; 440 parity checks, '
      'max diff 2.8e-14, out/PARITY.json). Published = copied from the paper as recorded in the repo; not reproduced; backbone, subset, '
      'threshold access differ as marked.', '']
md += ['## 1. PRMBench overall + categories (PRMBench T3 / PRISM T7 / R-PRM T2 format)', '',
       '| source | backbone / PRM | row | ' + ' | '.join(T7) + ' |', '|' + '---|' * (3 + len(T7))]
for r in rows:
    md.append(f"| {'ours' if r['source'].startswith('ours') else 'published'} | {r['prm']} | {r['row']} | " + ' | '.join(f2(r[k]) if r[k] is not None else '—' for k in T7) + ' |')
md += ['', '## 2. PRISM Table 2 rates (positive = valid step)', '', '| source | PRM | row | FPR | FNR | Precision | TPR | TNR | PRMScore | FPR @TPR 87.3 (labelled) | PRMScore @TPR 87.3 |', '|' + '---|' * 11]
for r in rows2:
    md.append(f"| {'ours' if r['source'].startswith('ours') else 'published'} | {r['prm']} | {r['row']} | " + ' | '.join(f2(r[k]) for k in ('FPR', 'FNR', 'Precision', 'TPR', 'TNR', 'PRMScore', 'matchedTPR87_FPR', 'matchedTPR87_PRMScore')) + ' |')
md += ['', '## 3. Paired bootstrap of overall PRMScore (2000 draws; PRMBench grouped by 707 source groups, Socratic by source problem)', '',
       '| benchmark | PRM | contrast | delta PRMScore [95% CI] | delta within-AUC [95% CI] |', '|---|---|---|---|---|']
for key, cr in R.items():
    b, prm, rep = key.split('|')
    for pair, v in cr['boot'].items():
        o, a = v['official'], v['auc']
        md.append(f"| {b} | {PL[prm]} | {pair} | {o['delta']:+.2f} [{o['ci'][0]:+.2f}, {o['ci'][1]:+.2f}] | {a['delta']:+.4f} [{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}] |")
md += ['', '## 4. Socratic-PRMBench: overall and per reasoning pattern (mean of the paper\'s subtype PRMScores; subtype columns in the CSV)', '',
       '| source | model | row | Overall | ' + ' | '.join(PATTERNS) + ' |', '|' + '---|' * (4 + len(PATTERNS))]
for r in srows:
    md.append(f"| {'ours' if r['source'].startswith('ours') else 'published'} | {r['model']} | {r['row']} | {f2(r['Overall'])} | " + ' | '.join(f2(r[f'{p} (mean of subtypes)']) for p in PATTERNS) + ' |')
md += ['', '## 5. Other papers\' PRMBench protocols on our continuous scores', '', '| protocol | PRM | row | value | note |', '|---|---|---|---|---|']
for r in prow:
    v = r['value']; md.append(f"| {r['protocol']} | {r['prm']} | {r['row']} | {v:.4f} | {r['extra']} |" if v < 1.5 else f"| {r['protocol']} | {r['prm']} | {r['row']} | {v:.2f} | {r['extra']} |")
md += ['', '## 6. Published PRMBench overall leaderboard (context, not reproduced)', '', '| row | PRMScore | access | source |', '|---|---|---|---|']
md += [f'| {a} | {b} | {c} | {d} |' for a, b, c, d in PUB_OVERALL]
(O / 'TABLES.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md[:80]))
