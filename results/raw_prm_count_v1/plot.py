"""Chart from RESULTS.json: PRMScore and steps flagged per answer, by count source (ranking fixed)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
A = [(None, 'GAP\n(reference)', '#52514e'), ('SPEC8', 'Spectral\n8 GAP votes', '#2a78d6'),
     ('SPEC4_NATIVE + PCC', 'Spectral\n4 raw\nPRM votes', '#eb6834'), ('DS4_NATIVE + PCC', 'DS-EM\n4 raw\nPRM votes', '#1baf7a'),
     ('MAJ_NATIVE', 'Majority\n4 raw\nPRM votes', '#eda100'), ('SPEC12 + PCC', 'Spectral\n4 raw +\n8 GAP votes', '#6250d6')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
SPEC8_FLAGS = 2.55  # binary_voters_ensemble_v1/PRM_COUNT.json
fig, axs = plt.subplots(1, 2, figsize=(15, 6)); x = np.arange(len(A))
for ax, key in zip(axs, ('prmscore', 'flags')):
    v, t = [], []
    for a, _, _ in A:
        if a is None:
            v.append(R['gap'] if key == 'prmscore' else 2.17); t.append(f'{v[-1]:.2f}')
        elif a == 'SPEC8':
            v.append(R['spec8_pcc'] if key == 'prmscore' else SPEC8_FLAGS); t.append(f'{v[-1]:.2f}')
        else:
            o = R['arms'][a]; v.append(o['prmscore'] if key == 'prmscore' else o['mean_flags']); d = o['minus_GAP']
            t.append(f'{v[-1]:.2f}' + (f"\n{d['delta']:+.2f}\n[{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]" if key == 'prmscore' else ''))
    base = 68 if key == 'prmscore' else 0
    ax.bar(x, np.array(v) - base, bottom=base, color=[c for *_, c in A], width=.62, edgecolor=SURF, lw=2)
    for xi, vi, ti in zip(x, v, t):
        ax.text(xi, vi + (.08 if key == 'prmscore' else .03), ti, ha='center', va='bottom', color=INK, fontsize=8)
    ref, lab = (R['ceiling'], 'True count (ceiling, uses labels)') if key == 'prmscore' else (R['true_mean_count'], 'True mean number of wrong steps')
    ax.axhline(ref, color=INK2, lw=1, ls='-.'); ax.text(len(A) - .5, ref + (.1 if key == 'prmscore' else .04), f'{lab}: {ref:.2f}', color=INK2, fontsize=8.5, ha='right')
    ax.set_ylim(base, ref * (1.02 if key == 'prmscore' else 1.5)); ax.set_xticks(x, [l for _, l, _ in A])
    ax.set_title('PRMScore (axis starts at 68; labels: difference vs GAP, 95% CI)' if key == 'prmscore' else 'Steps flagged per answer',
                 loc='left', color=INK, fontsize=11.5, pad=10)
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
fig.suptitle('How many steps to flag (ranking fixed: L-SML on 8 GAP votes). Raw PRM votes = each PRM\'s own decision, reward < 0.5',
             x=.01, ha='left', color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(HERE / '01_raw_prm_count.png', dpi=150); print('ok')
