"""Chart from RESULTS.json: PRMScore vs total flag budget, for our allocation and the true allocation."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BLUE, AQUA = '#2a78d6', '#1baf7a'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6))
for ax, (b, t) in zip(axs, (('prmbench', 'PRMBench'), ('socratic', 'Socratic-PRMBench'))):
    r = R[b]; C = r['cells']
    for nm, col, lab in (('TRUE', AQUA, 'True allocation across answers (labels)'), ('OURS', BLUE, 'Our allocation (raw PRM + TELE spectral count)')):
        x = [d['ratio'] for d in r['curve'][nm]]; y = [d['prmscore'] for d in r['curve'][nm]]
        ax.plot(x, y, color=col, lw=2, label=lab)
    ax.plot(r['budget_ratio_ours'], C['OURS']['prmscore'], 'o', ms=9, color=BLUE, mec=SURF, mew=2)
    ax.annotate(f"our method\n{C['OURS']['prmscore']:.2f}", (r['budget_ratio_ours'], C['OURS']['prmscore']), xytext=(0, -34),
                textcoords='offset points', ha='center', color=INK, fontsize=8.5)
    ax.plot(r['budget_ratio_gap'], C['GAP']['prmscore'], 's', ms=8, color=INK2, mec=SURF, mew=2)
    ax.annotate(f"GAP\n{C['GAP']['prmscore']:.2f}", (r['budget_ratio_gap'], C['GAP']['prmscore']), xytext=(-26, -30),
                textcoords='offset points', ha='center', color=INK, fontsize=8.5)
    ax.plot(1, C['TRUE']['prmscore'], 'o', ms=9, color=AQUA, mec=SURF, mew=2)
    ax.annotate(f"true counts\n{C['TRUE']['prmscore']:.2f}", (1, C['TRUE']['prmscore']), xytext=(-34, -30), textcoords='offset points',
                ha='center', color=INK, fontsize=8.5)
    ax.axvline(1, color=GRID, lw=1.2, ls='--')
    ax.set_xlabel('Total steps flagged / total wrong steps (budget)'); ax.set_title(
        f"{t}: budget explains {max(0, 100 * r['B1']):.0f}% of the gap, allocation {100 * r['B2']:.0f}%", loc='left', color=INK, fontsize=11.5, pad=8)
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel('PRMScore'); axs[0].legend(loc='lower right', frameon=False, fontsize=8.5)
fig.suptitle('Where the gap to the true count lies: how many steps in total (budget) vs which answers get them (allocation). Ranking inside answers fixed.',
             x=.01, ha='left', color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(HERE / '01_budget_vs_allocation.png', dpi=150); print('ok')
