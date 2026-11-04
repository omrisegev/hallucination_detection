"""python plot.py -> 01_c10_vs_c4.png, 02_failing_groups.png"""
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
PANELS = [('prmbench', 'R1', 'PRMBench (representation R1)'), ('prmbench', 'R0', 'PRMBench (R0, bridge)'),
          ('socratic', 'R0', 'Socratic (R0)')]

fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
for ax, (bench, rep, title) in zip(axs, PANELS):
    x = np.arange(4)
    for i, (a, b, col, nm) in enumerate([('C4_0', 'lsml_rank', '#9db8d3', 'C4 (min k=0) − L-SML ranking'),
                                         ('C10_0', 'C4_0', '#2a7ab9', 'C10 (orientation from group fit) − C4')]):
        d = [R[f'{bench}|{p}|{rep}'][a][f'minus_{b}'] for p in PR]
        v = np.array([o['delta'] for o in d]); ci = np.array([o['ci'] for o in d])
        ax.bar(x + (i - .5) * .36, v, .34, color=col, label=nm, zorder=3)
        ax.errorbar(x + (i - .5) * .36, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt='none', ecolor='#333', capsize=2, zorder=4)
    ax.axhline(0, color='#333', lw=.8); ax.set_xticks(x, L); ax.set_title(title, fontsize=10)
axs[0].set_ylabel('PRMScore difference (points), 95% CI'); axs[2].legend(frameon=False, fontsize=8.5, loc='upper right')
fig.suptitle('C10: each member of a 3+ group takes its sign from the group\'s own rank-one fit (one change vs C4, min k = 0)', fontsize=10.5)
fig.tight_layout(); fig.savefig(HERE / '01_c10_vs_c4.png', dpi=150)

# label-free: groups of >= 3 whose vote eigenvector has a non-positive entry, before vs after reorientation
fig, ax = plt.subplots(figsize=(11, 3.8))
labels, before, after, flipped = [], [], [], []
for bench, rep, _ in PANELS:
    for p, nm in zip(PR, L):
        gs = [g for g in R[f'{bench}|{p}|{rep}']['_diag']['C10']['groups'].values() if g['size'] >= 3]
        labels.append(f'{bench[:4]} {rep}\n{nm}')
        before.append(sum(min(g['vote_u_before']) <= 0 for g in gs)); after.append(sum(min(g['vote_u_after']) <= 0 for g in gs))
        flipped.append(sum(len(g.get('flipped', [])) for g in gs))
x = np.arange(len(labels))
ax.bar(x - .2, before, .38, color='#d9822b', label='failing groups, C4 orientation', zorder=3)
ax.bar(x + .2, after, .38, color='#2a7ab9', label='failing groups, C10 orientation', zorder=3)
for xi, f in zip(x, flipped):
    ax.text(xi, max(before + after) + .15, f'{f} flipped', ha='center', fontsize=7.5)
ax.set_xticks(x, labels, fontsize=7.5); ax.set_ylabel('failing groups\n(size ≥ 3, vote-eigenvector entry ≤ 0)', fontsize=9)
ax.set_ylim(0, max(before + after) + .6); ax.legend(frameon=False, fontsize=8.5, loc='upper left')
ax.set_title('Label-free check: does fixing member signs remove the "no rank-one structure" groups?', fontsize=10)
fig.tight_layout(); fig.savefig(HERE / '02_failing_groups.png', dpi=150); print('ok')
