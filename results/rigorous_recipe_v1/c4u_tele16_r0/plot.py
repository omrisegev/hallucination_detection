"""Charts for C4U-T16-R0 vs TELE16. python plot.py -> 01_vs_tele16.png, 02_ladder.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / 'RESULTS.json').read_text())['summary']
S516 = json.loads((HERE.parent / 'c4u_tele16/RESULTS.json').read_text())['summary']     # same draws (asserted in run.py)
CELLS = list(S)
LAB = [k.split('|')[1].replace('qwen_prm_7b', 'Qwen-7B').replace('qwen_prm_72b', 'Qwen-72B')
       .replace('pure_prm', 'PURE').replace('rlhflow_prm', 'RLHFlow') for k in CELLS]
INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
x = np.arange(len(CELLS))


def contrast(k, name):
    if name == 'R1':
        return S516[k.replace('|R0', '|R1')]['contrasts']['C4U-T16 - TELE16']
    return S[k]['contrasts'][name]


def style(ax, ylabel):
    ax.axhline(0, color=INK, lw=.8)
    ax.grid(axis='y', color=GRID, lw=.7); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_xticks(x, LAB); ax.set_ylabel(ylabel, color=MUTED); ax.tick_params(colors=MUTED)


# 1. Differences from TELE16 with refit 95% CIs
SER = [('C4U-T16-R0 rank+GAP - TELE16', 'C4.U ranking only, R0, GAP count', AQUA, -.22),
       ('C4U-T16-R0 - TELE16', 'all C4.U stages, R0 (C4U-T16-R0)', BLUE, 0.),
       ('R1', 'all C4.U stages, R1 (Step 516, context)', ORANGE, .22)]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURF)
for ax, m, yl, fmt in ((axes[0], 'prm', 'PRMScore difference from TELE16', '{:+.2f}'),
                       (axes[1], 'auc', 'within-AUC difference from TELE16', '{:+.3f}')):
    ax.set_facecolor(SURF)
    for cn, lab, col, dx in SER:
        for i, k in enumerate(CELLS):
            co = contrast(k, cn)[m]
            ax.plot([i + dx] * 2, co['refit_ci'], color=col, lw=3, solid_capstyle='round', zorder=2)
            ax.plot(i + dx, co['point'], 'o', ms=8, color=col, mec=SURF, mew=2, zorder=3,
                    label=lab if i == 0 else None)
            if cn == 'C4U-T16-R0 - TELE16':
                ax.annotate(fmt.format(co['point']), (i + dx, co['refit_ci'][1]), xytext=(0, 4),
                            textcoords='offset points', ha='center', fontsize=8.5, color=INK)
    style(ax, yl)
axes[0].set_title('PRMScore (official)', loc='left', fontsize=11, color=INK)
axes[1].set_title('Within-answer ranking (within-AUC)', loc='left', fontsize=11, color=INK)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9, labelcolor=MUTED)
fig.suptitle('PRMBench, telemetry only: C4.U stages on R0 vs TELE16 (dot = full data, bar = refit 95% CI, '
             f'{S[CELLS[0]]["B"]} draws)', x=.01, ha='left', fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, .08, 1, .95))
fig.savefig(HERE / '01_vs_tele16.png', dpi=150, facecolor=SURF)

# 2. Absolute PRMScore along the ladder
LAD = [('TELE16', 'TELE16'), ('C4U-T16-R0 rank+GAP', '+ C4.U ranking (GAP count)'),
       ('C4U-T16-R0', '+ C4.U count = C4U-T16-R0'), ('C4U-T16', 'C4U-T16 on R1 (Step 516)'),
       ('C4.U', 'C4.U with PRM (context)')]
fig, axes = plt.subplots(1, len(CELLS), figsize=(14, 4.4), sharey=True, facecolor=SURF)
for ax, k, lab in zip(axes, CELLS, LAB):
    ax.set_facecolor(SURF)
    v = [S[k]['arms'][a]['prm']['point'] for a, _ in LAD]
    cols = [MUTED, AQUA, BLUE, ORANGE, MUTED]
    ax.plot(range(3), v[:3], color=GRID, lw=2, zorder=1)
    for j, (val, col) in enumerate(zip(v, cols)):
        hollow = j == 4
        ax.plot(j, val, 'o', ms=9 if j == 2 else 7, color=col, mec=col, mew=2, zorder=3, mfc=SURF if hollow else col)
        ax.annotate(f'{val:.2f}', (j, val), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8,
                    color=INK)
    ax.set_xticks(range(len(LAD)), [t for _, t in LAD], rotation=35, ha='right', fontsize=8, color=MUTED)
    ax.set_title(lab, loc='left', fontsize=11, color=INK)
    ax.grid(axis='y', color=GRID, lw=.7); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED)
axes[0].set_ylabel('PRMScore (official)', color=MUTED)
fig.suptitle('PRMBench, telemetry only on R0: from TELE16 to C4U-T16-R0, one change at a time (full data)', x=.01,
             ha='left', fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, .93))
fig.savefig(HERE / '02_ladder.png', dpi=150, facecolor=SURF)
print('wrote 01_vs_tele16.png 02_ladder.png')
