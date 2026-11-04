"""python plot.py -> 01_within_rule.png"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PR = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']; L = ['Qwen-7B', 'Qwen-72B', 'PURE', 'RLHFlow']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6'})
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for ax, (bench, rep, title) in zip(axs, [('prmbench', 'R1', 'PRMBench (representation R1)'), ('socratic', 'R0', 'Socratic (transfer, representation R0)')]):
    x = np.arange(4)
    for i, (a, b, col, nm) in enumerate([('C4', 'lsml_rank', '#2a7ab9', 'C4 (equal weights in group) − L-SML ranking'),
                                         ('C5', 'C4', '#d9822b', 'C5 (SML in group) − C4')]):
        d = [R[f'{bench}|{p}|{rep}'][a][f'minus_{b}'] for p in PR]
        v = np.array([o['delta'] for o in d]); ci = np.array([o['ci'] for o in d])
        ax.bar(x + (i - .5) * .36, v, .34, color=col, label=nm, zorder=3)
        ax.errorbar(x + (i - .5) * .36, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt='none', ecolor='#333', capsize=2, zorder=4)
    ax.axhline(0, color='#333', lw=.8); ax.set_xticks(x, L); ax.set_title(title, fontsize=10)
axs[0].set_ylabel('PRMScore difference (points), 95% CI'); axs[0].legend(frameon=False, fontsize=8.5, loc='lower left')
fig.suptitle('Inside the group: equal weights (majority / mean) vs SML, same rule on the ranking and count sides', fontsize=10.5)
fig.tight_layout(); fig.savefig(HERE / '01_within_rule.png', dpi=150); print('ok')
