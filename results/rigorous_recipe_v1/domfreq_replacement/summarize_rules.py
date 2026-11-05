"""python summarize_rules.py -> RULES_SUMMARY.json, 04_rules_heatmap.png (reads rules/*.json from run_rules.py)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

HERE = Path(__file__).resolve().parent
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
FEATS = ['JS_flat16', 'JS_sent32', 'SUR_sent8']
BANKS = ['BASE', 'DROP'] + [f'REP_{f}' for f in FEATS] + [f'ADD_{f}' for f in FEATS] + ['ADD3', 'DROP_ADD3']
RULES = ['C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10']
PANELS = [('prmbench', 'R1', 'PRMBench R1'), ('prmbench', 'R0', 'PRMBench R0 (bridge)'), ('socratic', 'R0', 'Socratic')]
R = {(b, p, rep): json.loads((HERE / 'rules' / f'{b}_{p}_{rep}.json').read_text()) for b, _, rep, in [(x[0], 0, x[1]) for x in PANELS] for p in PRMS}

S = {}
for b, rep, title in PANELS:
    for bank in BANKS:
        for rule in RULES:
            d = []
            for p in PRMS:
                o = R[(b, p, rep)][f'{bank}|{rule}']
                m = o.get('minus_C10_BASE', {'official': {'delta': 0., 'ci': [0., 0.]}})['official']
                s = o.get('minus_same_rule_BASE', {'official': {'delta': 0., 'ci': [0., 0.]}})['official']
                d.append(dict(prmscore=o['gap_prmscore'], wauc=o['within_auc'], vs_c10=m['delta'], vs_c10_ci=m['ci'],
                              vs_same=s['delta'], vs_same_ci=s['ci'], prev=o['prev'], new_groups=o.get('new_groups')))
            S[f'{b}|{rep}|{bank}|{rule}'] = dict(
                cells=d, mean_vs_c10=float(np.mean([x['vs_c10'] for x in d])), min_vs_c10=float(min(x['vs_c10'] for x in d)),
                sig_above_c10=int(sum(x['vs_c10_ci'][0] > 0 for x in d)), sig_below_c10=int(sum(x['vs_c10_ci'][1] < 0 for x in d)),
                sig_above_same=int(sum(x['vs_same_ci'][0] > 0 for x in d)), sig_below_same=int(sum(x['vs_same_ci'][1] < 0 for x in d)))
# any (bank, rule) that is >= C10 BASE in all 8 headline cells (PRMBench R1 + Socratic)?
both = {}
for bank in BANKS:
    for rule in RULES:
        v = [x['vs_c10'] for k in (f'prmbench|R1|{bank}|{rule}', f'socratic|R0|{bank}|{rule}') for x in S[k]['cells']]
        lo = [x['vs_c10_ci'][0] for k in (f'prmbench|R1|{bank}|{rule}', f'socratic|R0|{bank}|{rule}') for x in S[k]['cells']]
        hi = [x['vs_c10_ci'][1] for k in (f'prmbench|R1|{bank}|{rule}', f'socratic|R0|{bank}|{rule}') for x in S[k]['cells']]
        both[f'{bank}|{rule}'] = dict(mean8=float(np.mean(v)), min8=float(min(v)), sig_above=int(sum(l > 0 for l in lo)),
                                     sig_below=int(sum(h < 0 for h in hi)), never_sig_below=bool(all(h >= 0 for h in hi)))
S['_headline8'] = both
(HERE / 'RULES_SUMMARY.json').write_text(json.dumps(S, indent=1, default=float))
top = sorted(both.items(), key=lambda kv: -kv[1]['mean8'])[:10]
for k, v in top:
    print(f"{k:24s} mean8 {v['mean8']:+.2f} min8 {v['min8']:+.2f} sig above {v['sig_above']} below {v['sig_below']}")
print('never significantly below C10 in all 8 cells:', [k for k, v in both.items() if v['never_sig_below'] and k != 'BASE|C10'])

# ---------------------------------------------------------------- heatmap: mean over 4 PRMs of (rule, bank) minus C10 BASE
cmap = LinearSegmentedColormap.from_list('div', ['#e34948', '#f0efec', '#2a78d6'])
fig, axs = plt.subplots(1, 3, figsize=(15, 5.6))
for ax, (b, rep, title) in zip(axs, PANELS):
    A = np.array([[S[f'{b}|{rep}|{bank}|{rule}']['mean_vs_c10'] for rule in RULES] for bank in BANKS])
    lim = 3.
    ax.imshow(np.clip(A, -lim, lim), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
    for i, bank in enumerate(BANKS):
        for j, rule in enumerate(RULES):
            s = S[f'{b}|{rep}|{bank}|{rule}']
            ax.text(j, i, f"{A[i, j]:+.2f}\n{s['sig_above_c10']}↑{s['sig_below_c10']}↓", ha='center', va='center', fontsize=6.8, color='#0b0b0b')
    ax.set_xticks(range(len(RULES)), RULES); ax.set_yticks(range(len(BANKS)), BANKS if ax is axs[0] else [''] * len(BANKS))
    ax.set_title(title, fontsize=10); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.suptitle('Every rule (C4–C10) on every input bank: mean PRMScore minus C10 on the original bank over the 4 PRMs\n'
             '(n↑ / n↓ = PRMs with the paired 95% CI above / below 0; colour clipped at ±3)', fontsize=10.5)
fig.tight_layout(); fig.savefig(HERE / '04_rules_heatmap.png', dpi=150, facecolor='#fcfcfb')
print('ok')
