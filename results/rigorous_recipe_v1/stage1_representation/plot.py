"""Charts for stage 1.   python plot.py  -> 01_ladder.png, 02_model_checks.png, 03_q_curve.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PRMS = list(R)
LBL = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
RUNGS = ['R0', 'R1', 'R2', 'R3']
NAME = {'R0': 'R0 recipe', 'R1': 'R1 rank-normal map', 'R2': 'R2 center + global SD', 'R3': 'R3 one PRM view'}
COL = {'R0': '#6b6b6b', 'R1': '#2a7ab9', 'R2': '#d9822b', 'R3': '#7a4fb5'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6})
x = np.arange(len(PRMS))

# 1. ladder: each rung minus R0 (count arm), and R0 minus AUTO+GAP for context
fig, ax = plt.subplots(figsize=(8.5, 4.2))
w = .22
for i, (rung, key) in enumerate([('R0', 'minus_AUTO+GAP'), ('R1', 'minus_R0_COUNT'), ('R2', 'minus_R0_COUNT'),
                                 ('R3', 'minus_R0_COUNT')]):
    d = [R[p][f'{rung}_COUNT'][key]['official'] for p in PRMS]
    v = np.array([o['delta'] for o in d]); ci = np.array([o['ci'] for o in d])
    if rung == 'R0':
        continue
    ax.bar(x + (i - 2) * w, v, w * .9, color=COL[rung], label=NAME[rung] + ' − R0', zorder=3)
    ax.errorbar(x + (i - 2) * w, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt='none', ecolor='#333', lw=1, capsize=2, zorder=4)
ax.axhline(0, color='#333', lw=.8)
ax.set_xticks(x, [LBL[p] for p in PRMS]); ax.set_ylabel('PRMScore difference vs recipe (points)')
ax.set_title('Stage 1 ladder on PRMBench: each rung minus the locked recipe (count arm), 95% paired CI')
ax.legend(frameon=False, fontsize=9, loc='lower left')
fig.tight_layout(); fig.savefig(HERE / '01_ladder.png', dpi=150); plt.close(fig)

# 2. model checks
fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
w = .2
def bars(ax, f, title, ylab):
    for i, rung in enumerate(RUNGS):
        ax.bar(x + (i - 1.5) * w, [f(R[p]['_diag'][rung]) for p in PRMS], w * .9, color=COL[rung], label=NAME[rung], zorder=3)
    ax.set_xticks(x, [LBL[p] for p in PRMS]); ax.set_title(title, fontsize=10); ax.set_ylabel(ylab)
bars(axs[0, 0], lambda d: d['rank1_offblock_resid'], 'Between-group rank-1 misfit (lower = closer to the model)', 'relative residual')
bars(axs[0, 1], lambda d: d['k_stability']['ari_min'], 'Group stability: worst ARI, 20 bootstraps', 'ARI (min)')
ax = axs[1, 0]
for i, rung in enumerate(RUNGS):
    ax.bar(x + (i - 1.5) * w, [R[p]['_diag'][rung]['prev_spectral'] for p in PRMS], w * .9, color=COL[rung], label=NAME[rung], zorder=3)
    ax.scatter(x + (i - 1.5) * w, [R[p]['_diag'][rung]['prev_dsem'] for p in PRMS], marker='_', s=120, color='#111', zorder=5)
ax.scatter(x, [R[p]['_truth_label_diag']['prevalence'] for p in PRMS], marker='*', s=120, color='#c0392b', zorder=6, label='true (label diagnostic)')
ax.set_xticks(x, [LBL[p] for p in PRMS]); ax.set_ylabel('error prevalence')
ax.set_title('Estimated prevalence: bars spectral, black tick DS-EM', fontsize=10); ax.legend(frameon=False, fontsize=8)
ax = axs[1, 1]
L = np.arange(1, 5)
for rung in RUNGS:
    ax.plot(L, np.mean([R[p]['_diag'][rung]['lag_votes'] for p in PRMS], 0), '-o', color=COL[rung], lw=2, ms=5, label=NAME[rung])
ax.plot(L, np.mean([R[p]['_truth_label_diag']['lag_labels'] for p in PRMS], 0), '--*', color='#c0392b', lw=2, ms=8, label='labels (diagnostic)')
ax.set_xticks(L); ax.set_xlabel('lag (steps)'); ax.set_ylabel('within-answer correlation')
ax.set_title('Lag profile of the group votes (mean of 4 PRMs)', fontsize=10); ax.legend(frameon=False, fontsize=8)
axs[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(HERE / '02_model_checks.png', dpi=150); plt.close(fig)

# 3. q-curve and the label diagnostic of the PRM view
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
for rung in RUNGS:
    q = np.array([[a, b] for a, b in R[PRMS[0]]['_diag'][rung]['q_curve']])
    m = np.mean([[b for _, b in R[p]['_diag'][rung]['q_curve']] for p in PRMS], 0)
    ax.plot(q[:, 0], m, '-o', color=COL[rung], lw=2, ms=5, label=NAME[rung])
ax.axhline(np.mean([R[p]['_truth_label_diag']['prevalence'] for p in PRMS]), color='#c0392b', ls='--', label='true (diagnostic)')
ax.set_xlabel('vote threshold quantile q'); ax.set_ylabel('spectral prevalence (mean of 4 PRMs)')
ax.set_title('Prevalence vs vote threshold (flat = model fits)', fontsize=10); ax.legend(frameon=False, fontsize=8)
ax = axs[1]
bins = ['<15%', '15–35%', '>35%']
for rung in RUNGS:
    ax.plot(bins, np.mean([R[p]['_diag'][rung]['label_prm_view_err_mean_by_answer_errfrac'] for p in PRMS], 0), '-o', color=COL[rung], lw=2, ms=5, label=NAME[rung])
ax.set_xlabel("answer's error fraction"); ax.set_ylabel('mean PRM view on error steps')
ax.set_title('[label diag] PRM view on error steps (flat = model fits)\nR0=R1 and R2=R3 overlap', fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(HERE / '03_q_curve_and_composition.png', dpi=150); plt.close(fig)
print('ok')
