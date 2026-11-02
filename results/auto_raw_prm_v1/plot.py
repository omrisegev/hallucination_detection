"""Chart from RESULTS.json: PRMScore minus old AUTO+GAP, per PRM and benchmark (95% CI)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PRMS = [('qwen_prm_7b', 'Qwen-7B'), ('qwen_prm_72b', 'Qwen-72B'), ('pure_prm', 'PURE'), ('rlhflow_prm', 'RLHFlow')]
S = [('AUTO_RAW+GAP - AUTO+GAP', 'AUTO, PRM not z-scored, GAP', '#2a78d6'),
     ('AUTO+GLOBAL - AUTO+GAP', 'Old AUTO, global budgeted selection', '#eb6834'),
     ('AUTO_RAW+GLOBAL - AUTO+GAP', 'AUTO, PRM not z-scored, global budgeted selection', '#1baf7a')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True); x = np.arange(len(PRMS)); w = .26
for ax, (b, t) in zip(axs, (('prmbench', 'PRMBench'), ('socratic', 'Socratic-PRMBench'))):
    for i, (k, lab, col) in enumerate(S):
        d = [R[b]['cells'][p][k]['official'] for p, _ in PRMS]; v = np.array([e['delta'] for e in d])
        xs = x + (i - 1) * w
        ax.bar(xs, v, w * .9, color=col, edgecolor=SURF, lw=2, label=lab,
               yerr=[v - [e['ci'][0] for e in d], np.array([e['ci'][1] for e in d]) - v], ecolor=INK2, capsize=2, error_kw=dict(lw=.8))
        for xi, e in zip(xs, d):
            y = e['ci'][1] + .06 if e['delta'] >= 0 else e['ci'][0] - .06
            ax.text(xi, y, f"{e['delta']:+.2f}", ha='center', va='bottom' if e['delta'] >= 0 else 'top', color=INK, fontsize=7.5)
    ax.axhline(0, color=INK2, lw=1)
    base = ', '.join(f"{n} {R[b]['cells'][p]['AUTO+GAP']['gap_prmscore']:.1f}" for p, n in PRMS)
    ax.set_title(f'{t}\nold AUTO+GAP: {base}', loc='left', color=INK, fontsize=10.5, pad=8)
    ax.set_xticks(x, [n for _, n in PRMS]); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel('PRMScore minus old AUTO + GAP (points)'); axs[0].set_ylim(-3.2, 2.6)
axs[0].legend(loc='upper left', frameon=False, fontsize=8.5)
fig.suptitle('AUTO with a PRM that is not z-scored per answer: change vs the old AUTO + GAP (95% CI)', x=.01, ha='left', color=INK, fontsize=11.5)
fig.tight_layout(); fig.savefig(HERE / '01_auto_raw_prm.png', dpi=150); print('ok')
