"""Chart from CONTROLS.json: PRMScore minus GAP with 95% CI, raw information vs double counting."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'CONTROLS.json').read_text())['arms']
A = [('SPEC8', 'Spectral\n8 GAP votes\n(earlier)', '#2a78d6'),
     ('SPEC12', '4 raw + 8 GAP\n(PRM counted twice)', '#6250d6'),
     ('REPLACE8', 'Control 1: 4 raw + 4 TELE GAP\n(raw info, no double count)', '#1baf7a'),
     ('DOUBLE_WITHIN12', 'Control 2: 8 GAP + 4 in-answer\n(double count, no raw info)', '#eda100'),
     ('DOUBLE_GAP12', 'Control 3: 8 GAP + PRM GAP\nvotes duplicated (weight only)', '#e34948')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, ax = plt.subplots(figsize=(13, 5.6)); x = np.arange(len(A))
d = [R[a]['minus_GAP'] for a, _, _ in A]; v = np.array([e['delta'] for e in d])
lo = v - [e['ci'][0] for e in d]; hi = np.array([e['ci'][1] for e in d]) - v
ax.bar(x, v, .6, color=[c for *_, c in A], edgecolor=SURF, lw=2, yerr=[lo, hi], ecolor=INK2, capsize=3, error_kw=dict(lw=.9))
for xi, vi, e in zip(x, v, d):
    y = e['ci'][1] + .06 if vi >= 0 else e['ci'][0] - .06
    ax.text(xi, y, f"{vi:+.2f}\n[{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}]", ha='center', va='bottom' if vi >= 0 else 'top', color=INK, fontsize=8.5)
ax.axhline(0, color=INK2, lw=1); ax.text(len(A) - .5, .04, 'GAP = 70.97', color=INK2, fontsize=8.5, ha='right', va='bottom')
ax.set_xticks(x, [l for _, l, _ in A], fontsize=9); ax.set_ylabel('PRMScore minus GAP (points)'); ax.set_ylim(-1.8, 2.3)
ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.set_title('Where the count gain comes from: raw PRM information, not counting the PRM twice (95% CI)', loc='left', color=INK, fontsize=11.5, pad=10)
fig.tight_layout(); fig.savefig(HERE / '02_controls.png', dpi=150); print('ok')
