"""Chart from RESULTS.json: PRMScore minus the current count method (REPLACE8), per allocation signal (95% CI)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
A = [('UNIFORM', 'same k\nper answer'), ('LEN', 'answer\nlength'), ('SUM_MEAN', 'sum of raw\nPRM probs'), ('RATE_MEAN', 'per-step rate\n(mean of 4)'), ('RATE_LSML', 'per-step rate\n(L-SML)'), ('TRUE_ALLOC', 'true allocation\n(labels)')]
COL = {'UNIFORM': '#8a8984', 'LEN': '#8a8984', 'TRUE_ALLOC': '#c9c8c3'}
INK, INK2, GRID, SURF, BLUE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb', '#2a78d6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True); x = np.arange(len(A))
for ax, (b, t) in zip(axs, (('prmbench', 'PRMBench'), ('socratic', 'Socratic-PRMBench'))):
    d = [R[b][k]['minus_OURS'] for k, _ in A]; v = np.array([e['delta'] for e in d])
    ax.bar(x, v, .6, color=[COL.get(k, BLUE) for k, _ in A], edgecolor=SURF, lw=2,
           yerr=[v - [e['ci'][0] for e in d], np.array([e['ci'][1] for e in d]) - v], ecolor=INK2, capsize=3, error_kw=dict(lw=.8))
    for xi, e in zip(x, d):
        y = e['ci'][1] + .08 if e['delta'] >= 0 else e['ci'][0] - .08
        ax.text(xi, y, f"{e['delta']:+.2f}", ha='center', va='bottom' if e['delta'] >= 0 else 'top', color=INK, fontsize=8.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_title(f"{t}\ncurrent method (4 raw PRM + 4 telemetry GAP votes): {R[b]['OURS']['prmscore']:.2f}", loc='left', color=INK, fontsize=10.5, pad=8)
    ax.set_xticks(x, [l for _, l in A], fontsize=8); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel('PRMScore minus current method (points)'); axs[0].set_ylim(-5.4, 4.8)
fig.suptitle('Per-step rate vs sum of raw PRM error probability, same flag budget (95% CI; grey = controls and ceiling)', x=.01, ha='left', color=INK, fontsize=11.5)
fig.tight_layout(); fig.savefig(HERE / '01_rate_allocation.png', dpi=150); print('ok')
