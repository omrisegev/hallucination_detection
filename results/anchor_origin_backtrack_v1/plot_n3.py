"""Figure for N3 (RESULTS_N3.json)."""
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; R = json.loads((OUT / 'RESULTS_N3.json').read_text())
C = {'level': '#257de0', 'surprise': '#f47230', 'change': '#00b894', 'digits': '#f2a600'}; GR = '#666666'; TX = '#191919'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c',
                     'axes.labelcolor': TX, 'xtick.color': GR, 'ytick.color': GR})
rs = np.arange(-3, 6)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, (b, title) in zip(axs, (('processbench', 'ProcessBench dev, 1,095 wrong answers'), ('hard2verify', 'Hard2Verify, 140 wrong answers'))):
    r = R[b]
    for f, c in C.items():
        y = np.array(r['profile'][f]); ci = np.array(r['profile_ci'][f])
        ax.plot(rs, y, '-o', color=c, lw=2, ms=6, label=f)
        ax.fill_between(rs, ci[:, 0], ci[:, 1], color=c, alpha=.12, lw=0)
    ax.axvline(0, color=GR, lw=1, ls='--'); ax.axhline(0, color='#bdbdbd', lw=1)
    ax.set_xticks(rs); ax.set_xlabel('steps from the first error (0 = first error)'); ax.set_title(title, color=TX, fontsize=11)
    ax.grid(axis='y', color='#eeeeee')
axs[0].set_ylabel('family score (answer-z, position-detrended)'); axs[0].legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(OUT / 'fig4_n3_family_profiles.png', dpi=150)
