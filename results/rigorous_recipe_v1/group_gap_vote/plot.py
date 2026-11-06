"""python plot.py -> 01_vs_c10.png, 02_model_fit.png, 03_group_votes_labelled.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PL = ['Qwen-7B', 'Qwen-72B', 'PURE', 'RLHFlow']
BLUE, ORANGE, AQUA, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#8a8985'
INK, INK2, SURF = '#0b0b0b', '#52514e', '#fcfcfb'
plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#ebebea', 'axes.edgecolor': '#b5b4b0', 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
PANELS = [('prmbench', 'R1', 'PRMBench R1 (headline)'), ('prmbench', 'R0', 'PRMBench R0 (bridge)'), ('socratic', 'R0', 'Socratic')]
x = np.arange(4)

# 1: PRMScore difference from C10
fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, (b, rep, t) in zip(axs, PANELS):
    for off, a, col, lab in ((-.12, 'GV', BLUE, 'every group votes GAP on its own score'), (.12, 'GV_PRM', ORANGE, 'same, PRM group keeps majority')):
        v = np.array([[R[f'{b}|{p}|{rep}'][a]['minus_C10']['official'][k] if k == 'delta' else 0 for k in ('delta',)] +
                      R[f'{b}|{p}|{rep}'][a]['minus_C10']['official']['ci'] for p in PRMS])
        ax.errorbar(x + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', ms=6, color=col, lw=1.6, mec=SURF, mew=1, label=lab)
        auto = [R[f'{b}|{p}|{rep}']['AUTO+GAP']['gap_prmscore'] - R[f'{b}|{p}|{rep}']['C10']['gap_prmscore'] for p in PRMS]
    ax.scatter(x, auto, marker='_', s=260, color=GRAY, lw=2, label='AUTO+GAP (advisors\' reference)', zorder=3)
    ax.axhline(0, color=INK2, lw=.9); ax.set_xticks(x, PL); ax.set_title(t, fontsize=10)
axs[0].set_ylabel('PRMScore minus C10 (paired 95% CI)')
axs[0].legend(frameon=False, fontsize=8, loc='lower left')
fig.suptitle('Group vote = GAP on the group\'s continuous score, instead of the majority of member votes', fontsize=11)
fig.tight_layout(); fig.savefig(HERE / '01_vs_c10.png', dpi=150); plt.close(fig)

# 2: label-free model fit (cross-group rank-one residual) and the prevalence estimate
fig, axs = plt.subplots(2, 3, figsize=(14, 6.6))
w = .26
for j, (b, rep, t) in enumerate(PANELS):
    for i, (a, col, lab) in enumerate((('C10', GRAY, 'C10 (majority)'), ('GV', BLUE, 'GV'), ('GV_PRM', ORANGE, 'GV_PRM'))):
        axs[0, j].bar(x + (i - 1) * w, [R[f'{b}|{p}|{rep}'][a]['cross_residual'] for p in PRMS], w * .9, color=col, label=lab)
        axs[1, j].bar(x + (i - 1) * w, [R[f'{b}|{p}|{rep}'][a]['prev'] for p in PRMS], w * .9, color=col, label=lab)
    tp = R[f'{b}|{PRMS[0]}|{rep}']['_label']['true_prev']
    axs[1, j].axhline(tp, color=INK, lw=1, ls='--', label=f'true rate {tp:.3f} (labelled)')
    axs[0, j].set_title(t, fontsize=10)
    for ax in axs[:, j]:
        ax.set_xticks(x, PL); ax.set_axisbelow(True)
axs[0, 0].set_ylabel('cross-group off-diagonal residual\n(label-free; lower = closer to the model)')
axs[1, 0].set_ylabel('estimated error rate')
axs[0, 0].legend(frameon=False, fontsize=8, loc='upper left'); axs[1, 0].legend(frameon=False, fontsize=8, loc='upper left')
fig.suptitle('Does the cross-group layer fit the Jaffe model better, and is the error rate estimated better?', fontsize=11)
fig.tight_layout(); fig.savefig(HERE / '02_model_fit.png', dpi=150); plt.close(fig)

# 3: labelled diagnostic, Youden J of every group vote, majority vs GAP-on-score
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4), sharex=True, sharey=True)
for ax, (b, rep, t) in zip(axs, PANELS):
    for p, mk in zip(PRMS, ('o', 's', '^', 'D')):
        r = R[f'{b}|{p}|{rep}']
        jm = [d['J'] for d in r['C10']['label_group_votes']]; jg = [d['J'] for d in r['GV']['label_group_votes']]
        sz = [gi['size'] for gi in r['C10']['groups']]
        prm = r['C10']['prm_group']
        cols = [ORANGE if k == prm else BLUE for k in range(len(jm))]
        ax.scatter(jm, jg, s=[18 + 10 * s for s in sz], c=cols, marker=mk, edgecolor=SURF, lw=.8, label=PL[PRMS.index(p)])
    ax.plot([-.1, .7], [-.1, .7], ':', color=INK, lw=1)
    ax.set_title(t, fontsize=10); ax.set_xlabel('group vote quality, C10 majority (Youden J = TPR − FPR)')
axs[0].set_ylabel('group vote quality, GAP on group score')
h, l = axs[0].get_legend_handles_labels()
axs[0].legend(h, l, frameon=False, fontsize=8, loc='upper left', title='marker = PRM; orange = PRM group;\nsize = group size', title_fontsize=7.5)
fig.suptitle('Labelled diagnostic (not used to choose): is each group\'s vote better or worse? Above the diagonal = GAP on the score is better', fontsize=10.5)
fig.tight_layout(); fig.savefig(HERE / '03_group_votes_labelled.png', dpi=150); plt.close(fig)
print('ok')
