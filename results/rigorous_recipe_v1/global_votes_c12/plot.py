"""python plot.py -> 01_prevalence_vs_threshold.png"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
QS = (.5, .6, .7, .75, .8, .85, .9)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6'})
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
COL = {'prmbench': '#2a7ab9', 'socratic': '#d9822b'}
for k, r in R.items():
    bench, prm, rep = k.split('|')
    for key, ls in (('A', '-'), ('G', '--')):
        if f'{key}|0.5' not in r['_curve']:
            continue
        cur = [r['_curve'][f'{key}|{q}'] for q in QS]
        axs[0].plot([1 - q for q in QS], [c['prev'] for c in cur], ls, color=COL[bench], alpha=.7, lw=1.2)
        axs[1].plot(QS, [c['rho'] for c in cur], ls, color=COL[bench], alpha=.7, lw=1.2)
        axs[2].plot(QS, [c['diag_flat']['gap_prmscore'] - r['C10_0']['gap_prmscore'] for c in cur], ls, color=COL[bench], alpha=.7, lw=1.2)
axs[0].plot([0, .5], [0, .5], ':', color='#333', lw=1, label='estimate = vote rate 1−q')
for p, b in ((.158, 'prmbench'), (.343, 'socratic')):
    axs[0].axhline(p, color=COL[b], lw=.8, ls=':')
axs[0].set_xlabel('share of steps each channel votes "error" (1−q)'); axs[0].set_ylabel('estimated error rate (label-free)')
axs[0].set_title('The estimate follows the threshold\n(dotted horizontals: true rate, PRMBench .158 / Socratic .343)', fontsize=9.5)
axs[0].legend(frameon=False, fontsize=8.5, loc='upper left')
axs[1].axhline(0, color='#333', lw=.8); axs[1].set_xlabel('threshold quantile q')
axs[1].set_ylabel('between-answer variance share ρ'); axs[1].set_title('Answer heterogeneity: negative on per-answer z (solid),\npositive on global values (dashed, PRMBench only)', fontsize=9.5)
axs[2].axhline(0, color='#333', lw=.8); axs[2].set_xlabel('threshold quantile q')
axs[2].set_ylabel('PRMScore minus C10 (labelled diagnostic)'); axs[2].set_title('Labelled diagnostic, not used to pick q\n(blue PRMBench, orange Socratic)', fontsize=9.5)
fig.suptitle('C12: GAP replaced by one global threshold per channel (solid: same per-answer-z values; dashed: global values)', fontsize=10.5)
fig.tight_layout(); fig.savefig(HERE / '01_prevalence_vs_threshold.png', dpi=150); print('ok')
