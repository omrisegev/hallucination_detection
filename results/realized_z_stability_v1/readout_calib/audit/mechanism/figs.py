import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A = json.load(open('ANALYSIS.json')); A3 = json.load(open('ANALYSIS3.json'))
COL = {'top10': '#257de0', 'global': '#f47230', 'per_channel': '#00b894'}
LAB = {'top10': 'Top10 (method of record)', 'global': 'global mean', 'per_channel': 'per-channel'}
D = '/mnt/project-files/realized_z_stability_2026-11-28/agents/'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
k = 'prmbench/test'; names = list(A[k]['top10']['channels'])
fig, ax = plt.subplots(figsize=(8, 6)); y = np.arange(16)
for i, arm in enumerate(['top10', 'global', 'per_channel']):
    w = [A[k][arm]['channels'][n]['w'] for n in names]
    ax.barh(y + (i - 1) * .27, w, .25, color=COL[arm], label=LAB[arm])
ax.axvline(0, color='#666666', lw=.8); ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
ax.set_xlabel('L-SML effective weight (share of total |weight|, signed)'); ax.legend(frameon=False, loc='lower left')
ax.set_title('PRMBench test: L-SML weights per channel', loc='left'); ax.grid(axis='x', color='#eeeeee'); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(D + 'fig_mech_weights.png', dpi=150)
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, bk, m in ((axs[0], 'prmbench/test', 'PRMScore'), (axs[1], 'processbench/test', 'SLA')):
    rows = [('L-SML (as run)', lambda arm: A[bk][arm]['fused'][m]), ('equal weights', lambda arm: A[bk][arm]['oracle']['equal_own_signs'][m]),
            ('Top10 weights on this readout', lambda arm: A[bk][arm]['oracle']['top10_W_on_this_X'][m]),
            ('this arm\'s weights on Top10 readout', lambda arm: A[bk][arm]['oracle']['this_W_on_top10_X'][m]),
            ('L-SML, length/position removed', lambda arm: A3[bk][arm]['lsml']['main_resid'])]
    for i, arm in enumerate(['top10', 'global', 'per_channel']):
        ax.scatter([f(arm) for _, f in rows], np.arange(len(rows)) + (i - 1) * .18, s=40, color=COL[arm], label=LAB[arm], zorder=3, edgecolor='white', lw=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel(('PRMBench test PRMScore' if m == 'PRMScore' else 'ProcessBench test macro SLA')); ax.grid(axis='x', color='#eeeeee'); ax.set_axisbelow(True)
axs[1].set_yticklabels([]); axs[0].legend(frameon=False, fontsize=8, loc='lower left')
fig.suptitle('Which component explains the drop (test side)', x=.01, ha='left'); fig.tight_layout(); fig.savefig(D + 'fig_mech_oracles.png', dpi=150)
