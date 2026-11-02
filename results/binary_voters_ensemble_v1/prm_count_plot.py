"""Charts from PRM_COUNT.json: PRMScore and flags per answer, GAP vs counts from the label-free estimates."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'PRM_COUNT.json').read_text())
A = [('LSML8 + GAP', 'GAP\n(reference)', '#52514e'),
     ('LSML8 + count from DS-EM, all 8', 'DS-EM\nall 8 voters', '#1baf7a'),
     ('LSML8 + count from DS-EM, 4 PRMs only', 'DS-EM\n4 PRMs only', '#8fd6b9'),
     ('LSML8 + count from spectral, all 8', 'Spectral\nall 8 voters', '#eb6834'),
     ('LSML8 + count from spectral, 4 PRMs only', 'Spectral\n4 PRMs only', '#f5b08f')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4)); x = np.arange(len(A))
for ax, (key, title, base, ref, reft) in zip(axs, (
        ('prmscore', 'PRMScore (axis starts at 65)', 65, R['prmscore']['true count (ceiling)'], 'True count (ceiling, uses labels)'),
        ('mean_flagged', 'Steps flagged per answer', 0, R['true_mean_count'], 'True mean number of wrong steps'))):
    v = [R['prmscore'][a] if key == 'prmscore' else R['counts'][a][key] for a, _, _ in A]
    ax.bar(x, np.array(v) - base, bottom=base, color=[c for *_, c in A], width=.62, edgecolor=SURF, lw=2)
    for xi, vi, (a, _, _) in zip(x, v, A):
        t = f'{vi:.2f}'
        if key == 'prmscore' and a != 'LSML8 + GAP':
            d = R['contrasts'][a + ' - LSML8 + GAP']; t += f"\n{d['delta']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"
        ax.text(xi, vi + (.12 if key == 'prmscore' else .04), t, ha='center', va='bottom', color=INK, fontsize=8)
    ax.axhline(ref, color=INK2, lw=1, ls='-.'); ax.text(-.5, ref + (.15 if key == 'prmscore' else .05), f'{reft}: {ref:.2f}', color=INK2, fontsize=8.5)
    ax.set_xticks(x, [l for _, l, _ in A]); ax.set_ylim(base, ref * (1.03 if key == 'prmscore' else 1.55))
    ax.set_title(title, loc='left', color=INK, fontsize=12, pad=10); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
fig.suptitle('8 GAP voters, L-SML ranking: how many steps to flag, from GAP or from label-free estimates '
             '(PRMScore labels: difference vs GAP, 95% CI)', x=.01, ha='left', color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(HERE / '04_prm_only_count.png', dpi=150); print('ok')
