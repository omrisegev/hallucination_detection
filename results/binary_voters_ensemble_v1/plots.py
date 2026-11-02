"""Bar charts from RESULTS.json: 9 bars (8 voters + L-SML ensemble)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
SHORT = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
lab = lambda n: ('PRM ' if n.startswith('PRM_') else 'TELE16 ') + SHORT[n.split('_', 1)[1]]
V = R['voters']; names = [r['voter'] for r in V]
order = [n for n in names if n.startswith('PRM_')] + [n for n in names if n.startswith('TELE_')]
V = [next(r for r in V if r['voter'] == n) for n in order]
labels = [lab(n).replace(' ', '\n', 1) for n in order] + ['L-SML\nensemble']
BLUE, ORANGE, AQUA, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#6250d6'
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})


def frame(ax, title, ylabel):
    ax.set_title(title, loc='left', color=INK, fontsize=12, pad=12)
    ax.set_ylabel(ylabel); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


# 1. PRMScore
fig, ax = plt.subplots(figsize=(12, 5.2))
vals = [r['prmscore'] for r in V] + [R['ensembles']['LSML8']['prmscore']]
cols = [BLUE if n.startswith('PRM_') else ORANGE for n in order] + [VIOLET]
x = np.arange(9); base = 50
ax.bar(x, np.array(vals) - base, bottom=base, color=cols, width=.62, edgecolor=SURF, lw=2)
for xi, v in zip(x, vals):
    if xi == 8:
        ax.text(xi, v - .4, f'{v:.2f}', ha='center', va='top', color='white', fontsize=9, fontweight='bold')
    else:
        ax.text(xi, v + .25, f'{v:.2f}', ha='center', va='bottom', color=INK, fontsize=9)
refs = [('Majority vote of 8', R['ensembles']['MAJ8']['prmscore']), ('DS-EM of 8', R['ensembles']['DS8']['prmscore']),
        (f"Best continuous AUTO ({SHORT[R['best_auto'].split('_', 1)[1]]})", R['ensembles'][R['best_auto']]['prmscore'])]
for (t, v), ls, ty in zip(refs, ('--', ':', '-.'), (72.4, 71.1, 69.8)):
    ax.axhline(v, color=INK2, lw=1, ls=ls)
    ax.annotate(f'{t}: {v:.2f}', xy=(8.5, v), xytext=(8.75, ty), va='center', ha='left', color=INK2, fontsize=8.5,
                annotation_clip=False, arrowprops=dict(arrowstyle='-', color=INK2, lw=.6))
ax.set_xticks(x, labels); ax.set_xlim(-.6, 8.5); ax.set_ylim(base, 74)
frame(ax, 'PRMBench official PRMScore under GAP: 8 binary voters and their L-SML ensemble (axis starts at 50)', 'PRMScore')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label='PRM voter'), Patch(color=ORANGE, label='Telemetry voter (TELE16)'),
                   Patch(color=VIOLET, label='L-SML ensemble')], loc='upper left', frameon=False, ncol=3)
fig.tight_layout(); fig.subplots_adjust(right=.76); fig.savefig(HERE / '01_prmscore.png', dpi=150); plt.close(fig)

# 2-3. sensitivity and specificity: truth vs label-free estimates
for i, (key, name) in enumerate((('sens', 'Sensitivity  P(flag | error step)'), ('spec', 'Specificity  P(no flag | correct step)')), 2):
    fig, ax = plt.subplots(figsize=(11, 5.2)); w = .26
    tr = [r[f'true_{key}'] for r in V] + [R['ensembles']['LSML8'][key]]
    sp = [r[f'spec_{key}'] for r in V]; ds = [r[f'ds_{key}'] for r in V]
    ax.bar(x - w, tr, w, color=BLUE, edgecolor=SURF, lw=2, label='True (labels)')
    ax.bar(x[:8], sp, w, color=ORANGE, edgecolor=SURF, lw=2, label='Spectral estimate (no labels)')
    ax.bar(x[:8] + w, ds, w, color=AQUA, edgecolor=SURF, lw=2, label='DS-EM estimate (no labels)')
    for xi, v in zip(x, tr):
        ax.text(xi - w, v + .01, f'{v:.2f}', ha='center', va='bottom', color=INK, fontsize=8)
    ax.set_xticks(x, labels); ax.set_ylim(0, 1.08)
    frame(ax, f'{name}: true value vs label-free estimate from the 8 votes (ensemble: true only)', name.split()[0])
    ax.legend(loc='upper left', frameon=False, ncol=3, bbox_to_anchor=(0, 1.0))
    fig.tight_layout(); fig.savefig(HERE / f'0{i}_{"sensitivity" if key == "sens" else "specificity"}.png', dpi=150); plt.close(fig)
print('ok')
