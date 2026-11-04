"""Charts for stage 2.   python plot.py -> 01_vs_R1.png, 02_estimates.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text()); PRMS = list(R)
LBL = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
ARMS = ['V', 'M0_s', 'M0_p', 'M1_s', 'M1_p', 'M2_s', 'M2_p']
NAME = {'V': 'V  within-group SML vote', 'M0_s': 'M0 independent groups, rank s', 'M0_p': 'M0, rank by posterior',
        'M1_s': 'M1 + common factor, rank s', 'M1_p': 'M1, rank by posterior', 'M2_s': 'M2 + answer prior, rank s',
        'M2_p': 'M2, rank by posterior'}
COL = {'V': '#2a7ab9', 'M0_s': '#d9822b', 'M0_p': '#f0b27a', 'M1_s': '#7a4fb5', 'M1_p': '#c3a6e0', 'M2_s': '#2e8b57', 'M2_p': '#9fd3b4'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': .6})
x = np.arange(len(PRMS)); w = .11

fig, ax = plt.subplots(figsize=(10, 4.6))
for i, a in enumerate(ARMS):
    d = [R[p][a]['minus_R1']['official'] for p in PRMS]; v = np.array([o['delta'] for o in d]); ci = np.array([o['ci'] for o in d])
    xx = x + (i - 3) * w
    ax.bar(xx, v, w * .9, color=COL[a], label=NAME[a], zorder=3)
    ax.errorbar(xx, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt='none', ecolor='#333', lw=.8, capsize=1.5, zorder=4)
ax.axhline(0, color='#333', lw=.8)
for j, p in enumerate(PRMS):
    ax.plot([j - .42, j + .42], [R[p]['R0']['minus_R1']['official']['delta']] * 2 if 'minus_R1' in R[p]['R0'] else [np.nan] * 2, color='#111')
ax.set_xticks(x, [LBL[p] for p in PRMS]); ax.set_ylabel('PRMScore minus R1 (points)')
ax.set_title('Stage 2 on PRMBench: one-posterior arms minus the carried R1 count (95% paired CI)')
ax.legend(frameon=False, fontsize=8, ncol=2, loc='lower left')
fig.tight_layout(); fig.savefig(HERE / '01_vs_R1.png', dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
EST = [('R1', 'R1 (binary, unweighted vote)', '#6b6b6b'), ('V', 'V (binary, SML vote)', '#2a7ab9'),
       ('M0', 'M0', '#d9822b'), ('M1', 'M1', '#7a4fb5'), ('M2', 'M2', '#2e8b57'), ('TENSOR', 'tensor (continuous)', '#b03a2e')]
ww = .13
for i, (k, nm, col) in enumerate(EST):
    axs[0].bar(x + (i - 2.5) * ww, [R[p]['_diag'][k]['prev'] for p in PRMS], ww * .9, color=col, label=nm, zorder=3)
axs[0].scatter(x, [R[p]['_truth_label_diag']['prevalence'] for p in PRMS], marker='*', s=140, color='#111', zorder=5, label='true (diagnostic)')
axs[0].set_xticks(x, [LBL[p] for p in PRMS]); axs[0].set_ylabel('estimated error prevalence'); axs[0].set_title('Prevalence estimates', fontsize=10)
axs[0].legend(frameon=False, fontsize=7.5)
for i, a in enumerate(['R1'] + ARMS):
    col = '#6b6b6b' if a == 'R1' else COL[a]
    axs[1].bar(x + (i - 3.5) * .1, [R[p][a]['within_auc'] for p in PRMS], .09, color=col, zorder=3)
axs[1].set_ylim(.7, .87); axs[1].set_xticks(x, [LBL[p] for p in PRMS]); axs[1].set_ylabel('within-answer AUC')
axs[1].set_title('Ranking quality (R1 grey, then the arms in the order of chart 1)', fontsize=10)
for i, (k, nm, col) in enumerate(EST[:5]):
    axs[2].bar(x + (i - 2) * .15, [R[p]['_diag'][k]['label_ece'] for p in PRMS], .14, color=col, label=nm, zorder=3)
axs[2].set_xticks(x, [LBL[p] for p in PRMS]); axs[2].set_ylabel('ECE (lower = better calibrated)')
axs[2].set_title('[label diag] calibration of the step posterior', fontsize=10); axs[2].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(HERE / '02_estimates.png', dpi=150); plt.close(fig)
print('ok')
