"""Chart from RESULTS.json: PRMScore minus AUTO+GAP per PRM and benchmark (95% CI)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PRMS = [('qwen_prm_7b', 'Qwen-7B'), ('qwen_prm_72b', 'Qwen-72B'), ('pure_prm', 'PURE'), ('rlhflow_prm', 'RLHFlow')]
S = [('AUTO18+GAP', '18-signal ranking + GAP', '#2a78d6'), ('SPEC18', '(a) spectral count, 18 votes', '#eb6834'),
     ('SPEC18+FILL', '(a) + neighbor fill', '#f2a57e'), ('SPEC18G', "(b') spectral count, L-SML group votes", '#1baf7a'),
     ('SPEC18G+FILL', "(b') + neighbor fill", '#8fd8bb')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, axs = plt.subplots(1, 2, figsize=(15, 6), sharey=True); x = np.arange(len(PRMS)); w = .16
for ax, (b, t) in zip(axs, (('prmbench', 'PRMBench'), ('socratic', 'Socratic-PRMBench'))):
    for i, (k, lab, col) in enumerate(S):
        d = [R[f'{b}|{p}'][k]['minus_AUTO+GAP']['official'] for p, _ in PRMS]; v = np.array([e['delta'] for e in d])
        xs = x + (i - 2) * w
        ax.bar(xs, v, w * .92, color=col, edgecolor=SURF, lw=1.5, label=lab,
               yerr=[v - [e['ci'][0] for e in d], np.array([e['ci'][1] for e in d]) - v], ecolor=INK2, capsize=1.5, error_kw=dict(lw=.7))
    ax.axhline(0, color=INK2, lw=1)
    base = ', '.join(f"{n} {R[f'{b}|{p}']['AUTO+GAP']['gap_prmscore']:.1f}" for p, n in PRMS)
    ax.set_title(f'{t}\nAUTO+GAP: {base}', loc='left', color=INK, fontsize=10.5, pad=8)
    ax.set_xticks(x, [n for _, n in PRMS]); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel('PRMScore minus AUTO + GAP (points)'); axs[0].set_ylim(-3, 6.2)
axs[0].legend(loc='upper right', frameon=False, fontsize=8.5)
fig.suptitle('One PRM x backbone cell: 16 channels + answer-z PRM + raw PRM (95% CI)', x=.01, ha='left', color=INK, fontsize=11.5)
fig.tight_layout(); fig.savefig(HERE / '01_auto18_spectral.png', dpi=150); print('ok')
