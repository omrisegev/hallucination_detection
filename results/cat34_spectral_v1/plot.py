"""Chart from RESULTS.json: PRMScore minus AUTO+GAP per PRM, four arms (95% CI)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PRMS = [('qwen_prm_7b', 'Qwen-7B'), ('qwen_prm_72b', 'Qwen-72B'), ('pure_prm', 'PURE'), ('rlhflow_prm', 'RLHFlow')]
S = [('AUTO18+GAP', 'AUTO18 (raw PRM only) + GAP', '#9cc3ee'), ('AUTO18+SPEC18G', 'AUTO18 + spectral group count (locked recipe)', '#2a78d6'),
     ('CAT34+GAP', 'CAT34 (all 17 raw) + GAP', '#f2a57e'), ('CAT34+SPEC34G', 'CAT34 + spectral group count', '#eb6834')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, ax = plt.subplots(figsize=(11, 5.6)); x = np.arange(len(PRMS)); w = .2
for i, (k, lab, col) in enumerate(S):
    d = [R[p][k]['minus_AUTO+GAP']['official'] for p, _ in PRMS]; v = np.array([e['delta'] for e in d])
    xs = x + (i - 1.5) * w
    ax.bar(xs, v, w * .92, color=col, edgecolor=SURF, lw=1.5, label=lab,
           yerr=[v - [e['ci'][0] for e in d], np.array([e['ci'][1] for e in d]) - v], ecolor=INK2, capsize=2, error_kw=dict(lw=.8))
    for xi, e in zip(xs, d):
        y = e['ci'][1] + .05 if e['delta'] >= 0 else e['ci'][0] - .05
        ax.text(xi, y, f"{e['delta']:+.2f}", ha='center', va='bottom' if e['delta'] >= 0 else 'top', color=INK, fontsize=7.5)
ax.axhline(0, color=INK2, lw=1)
base = ', '.join(f"{n} {R[p]['AUTO+GAP']['gap_prmscore']:.1f}" for p, n in PRMS)
ax.set_title(f'PRMBench, PRMScore minus AUTO + GAP (95% CI)\nAUTO+GAP: {base}', loc='left', color=INK, fontsize=11, pad=8)
ax.set_xticks(x, [n for _, n in PRMS]); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.set_ylabel('points'); ax.set_ylim(-1.2, 2.7); ax.legend(loc='upper right', frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(HERE / '01_cat34_vs_auto18.png', dpi=150); print('ok')
