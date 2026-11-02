"""Chart from RESULTS.json: PRMScore minus GAP (95% CI) on PRMBench and Socratic, by count source."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
A = [('SPEC8', 'Spectral\n8 GAP votes', '#2a78d6'), ('REPLACE8', '4 raw PRM +\n4 TELE GAP\n(primary)', '#1baf7a'),
     ('SPEC12', '4 raw +\n8 GAP votes', '#6250d6'), ('SPEC4_RAW', '4 raw PRM\nvotes only', '#eb6834')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True); x = np.arange(len(A))
for ax, (b, title) in zip(axs, (('prmbench', 'PRMBench (development)'), ('socratic', 'Socratic-PRMBench (confirmation)'))):
    d = [R[b][a]['minus_GAP'] for a, _, _ in A]; v = np.array([e['delta'] for e in d])
    ax.bar(x, v, .6, color=[c for *_, c in A], edgecolor=SURF, lw=2,
           yerr=[v - [e['ci'][0] for e in d], np.array([e['ci'][1] for e in d]) - v], ecolor=INK2, capsize=3, error_kw=dict(lw=.9))
    for xi, vi, e in zip(x, v, d):
        y = e['ci'][1] + .08 if vi >= 0 else e['ci'][0] - .08
        ax.text(xi, y, f"{vi:+.2f}\n[{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}]", ha='center', va='bottom' if vi >= 0 else 'top', color=INK, fontsize=8.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.text(-.4, -1.4, f"GAP = {R[b]['GAP']['prmscore']:.2f}; true count = {R[b]['TRUE_K']['prmscore']:.2f}", color=INK2, fontsize=8.5, ha='left', va='bottom')
    ax.set_xticks(x, [l for _, l, _ in A], fontsize=9); ax.set_title(title, loc='left', color=INK, fontsize=11.5, pad=8)
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel('PRMScore minus GAP (points)'); axs[0].set_ylim(-1.5, 5.6)
fig.suptitle('Count from raw PRM votes: PRMScore gain over GAP, same ranking (95% CI, problem-level bootstrap on Socratic)',
             x=.01, ha='left', color=INK, fontsize=11.5)
fig.tight_layout(); fig.savefig(HERE / '01_socratic_confirmation.png', dpi=150); print('ok')
