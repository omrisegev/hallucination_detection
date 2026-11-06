"""Addendum chart: PRMScore minus the carry for the flag rules and their count-matched controls, per cell, C10 and C13.
python plot.py -> 01_flag_rules.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
CELLS = [k for k in R if not k.startswith('_')]
LAB = [('PRMB ' if k.startswith('prmbench') else 'Soc ') + k.split('|')[1].replace('_prm', '').replace('qwen_', 'Qwen-').replace('rlhflow', 'RLHFlow').replace('pure', 'PURE') for k in CELLS]
ARMS = [('HOLE', 'hole fill', '#2a6fdb'), ('HOLE.KM', 'hole: same count, carry ranking', '#9dbcf0'),
        ('FWD', 'forward extension', '#d9534f'), ('FWD.KM', 'forward: same count, carry ranking', '#f0aaa8'),
        ('FILL', 'naive fill (Step 491)', '#3c9d5d'), ('corr.pi1.RANK', 'HMM RANK, pi1 floored', '#888888')]

fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)
x = np.arange(len(CELLS)); wd = .8 / len(ARMS)
for ax, cn in zip(axes, ('C10', 'C13')):
    for i, (a, lab, col) in enumerate(ARMS):
        d = np.array([R[k][cn][f'{cn}.{a}']['minus_carry']['official']['delta'] for k in CELLS])
        ci = np.array([R[k][cn][f'{cn}.{a}']['minus_carry']['official']['ci'] for k in CELLS])
        xs = x - .4 + wd * (i + .5)
        ax.bar(xs, d, wd, color=col, label=lab)
        ax.errorbar(xs, d, yerr=[d - ci[:, 0], ci[:, 1] - d], fmt='none', ecolor='k', lw=.7, capsize=1.5)
    ax.axhline(0, color='k', lw=.8); ax.axvline(3.5, color='grey', ls=':', lw=1)
    ax.set_ylabel(f'PRMScore minus {cn}'); ax.set_ylim(-8.5, 4); ax.set_title(f'{cn}: flag rules vs the carry (95% paired bootstrap)')
    ax.grid(axis='y', alpha=.3)
axes[0].legend(ncol=3, fontsize=8, loc='lower left')
axes[1].set_xticks(x); axes[1].set_xticklabels(LAB, rotation=20)
fig.text(.01, .005, 'Gap between a rule and its "same count" bar = the value of WHERE the rule adds flags. Bars clipped at -8.5.', fontsize=8)
fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(HERE / '01_flag_rules.png', dpi=130)
