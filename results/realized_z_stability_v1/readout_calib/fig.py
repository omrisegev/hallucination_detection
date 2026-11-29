import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = json.load(open('SELECTION.json')); T = list(S['real']); B, O = '#257de0', '#f47230'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(10, 6)); y = np.arange(len(T))[::-1]
for k, c, dy, lab in (('processbench/test', B, .15, 'ProcessBench test'), ('prmbench/test', O, -.15, 'PRMBench test')):
    a = [S['real'][t][k]['top10'] for t in T]; b = [S['real'][t][k]['per_channel'] for t in T]
    for yi, ai, bi in zip(y + dy, a, b):
        ax.annotate('', xy=(bi, yi), xytext=(ai, yi), arrowprops=dict(arrowstyle='->', color=c, lw=1.5))
    ax.scatter(a, y + dy, s=40, facecolor='white', edgecolor=c, lw=1.5, zorder=3)
    ax.scatter(b, y + dy, s=40, color=c, zorder=3, label=lab)
ax.set_yticks(y); ax.set_yticklabels([f"{t}  ({S['per_channel_choice'][t]})" for t in T])
ax.axvline(.5, color='#999', lw=1, ls='--'); ax.grid(axis='x', color='#eee'); ax.set_axisbelow(True)
ax.set_xlabel('position x length stratified AUC (oriented), real test side')
ax.legend(frameon=False, loc='lower right')
ax.set_title('Readout chosen on synthetic V6-V8 only (in brackets): hollow = Top10 now, filled = chosen', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig('/mnt/project-files/realized_z_stability_2026-11-28/fig3_readout_calibration.png', dpi=150)
