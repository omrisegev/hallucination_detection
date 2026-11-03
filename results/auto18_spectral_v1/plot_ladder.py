"""Chart from RESULTS.json: the three changes stacked one on top of the other, PRMScore per PRM."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PRMS = [('qwen_prm_7b', 'Qwen-7B', '#2a78d6'), ('qwen_prm_72b', 'Qwen-72B', '#eb6834'), ('pure_prm', 'PURE', '#1baf7a'),
        ('rlhflow_prm', 'RLHFlow', '#7d55c7')]
STEPS = [('AUTO+GAP', 'AUTO + GAP\n(sent to advisors)'), ('AUTO18+GAP', '+ change 1:\nraw PRM in the ranking'),
         ('SPEC18G', '+ change 2:\nspectral count'), ('SPEC18G+FILL', '+ change 3:\nneighbor fill')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))
for ax, (b, t) in zip(axs, (('prmbench', 'PRMBench'), ('socratic', 'Socratic-PRMBench'))):
    for p, n, col in PRMS:
        y = [R[f'{b}|{p}'][k]['gap_prmscore'] for k, _ in STEPS]
        ax.plot(range(4), y, color=col, lw=2, marker='o', ms=8, mec=SURF, mew=2, zorder=3)
        ax.annotate(f'{n} {y[-1]:.1f}', (3, y[-1]), xytext=(10, 0), textcoords='offset points', va='center', color=INK, fontsize=9)
        ax.annotate(f'{y[0]:.1f}', (0, y[0]), xytext=(-10, 0), textcoords='offset points', va='center', ha='right', color=INK2, fontsize=8.5)
        prm = R[f'{b}|{p}']['PRM+GAP']['gap_prmscore']
        ax.plot([-.15, 3.15], [prm, prm], color=col, lw=1, ls=':', zorder=2)
    ax.set_title(t, loc='left', color=INK, fontsize=11.5, pad=8)
    ax.set_xticks(range(4), [l for _, l in STEPS], fontsize=8.8); ax.set_xlim(-.6, 3.75)
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel('PRMScore (official)')
axs[1].text(-.55, 50.6, 'dotted line = the PRM alone with GAP (same colour)', color=INK2, fontsize=8.5)
fig.suptitle('Each change is added on top of the previous one (single PRM x backbone cell, same cost as AUTO)',
             x=.01, ha='left', color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(HERE / '02_changes_stacked.png', dpi=150); print('ok')
