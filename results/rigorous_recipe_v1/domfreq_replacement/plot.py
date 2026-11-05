"""python plot.py -> 01_vs_c10.png, 02_fragility.png, 03_c12_curves.png (if thresholds/ exists)"""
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
FEATS = ['JS_flat16', 'JS_sent32', 'SUR_sent8']
BLUE, ORANGE, AQUA, YELLOW, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#8a8985'
INK, INK2 = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#ebebea', 'axes.edgecolor': '#b5b4b0', 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
PANELS = [('prmbench', 'R1', 'PRMBench (headline representation)'), ('socratic', 'R0', 'Socratic (transfer check)')]


def dci(o, key='minus_C10'):
    d = o[key]['official']; return d['delta'], d['ci'][0], d['ci'][1]


# ---------------------------------------------------------------- 1: each arm minus C10
fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), sharey='row')
x = np.arange(4)
for r, (b, rep, title) in enumerate(PANELS):
    for k, f in enumerate(FEATS):
        ax = axs[r, k]
        for off, arm, col, lab in ((-.2, 'DROP', GRAY, 'remove dominant_freq16'), (0, f'REP_{f}', BLUE, f'replace with {f}'),
                                   (.2, f'ADD_{f}', ORANGE, f'add {f}')):
            v = np.array([dci(R[f'{b}|{p}|{rep}'][arm]) for p in PRMS])
            ax.errorbar(x + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', ms=6, color=col, lw=1.6,
                        capsize=0, label=lab, mec='#fcfcfb', mew=1)
        ax.axhline(0, color=INK2, lw=.9)
        ax.set_xticks(x, PL)
        if r == 0: ax.set_title(f, fontsize=10)
        if k == 0: ax.set_ylabel(f'{title}\nPRMScore minus C10')
        if r == 0 and k == 0: ax.legend(frameon=False, fontsize=8, loc='lower left')
axs[1, 0].set_ylim(-8, 4.5)
y = axs[1, 1].get_ylim()
axs[1, 1].annotate('RLHFlow, replace: −23.8\n(estimated error rate .89; off scale)', xy=(3, -7.6), xytext=(1.2, -6.8), fontsize=8,
                   color=INK2, arrowprops=dict(arrowstyle='->', color=INK2, lw=.8))
fig.suptitle('Replacing or adding a continuous change channel in C10: difference from C10, paired bootstrap 95% CI', fontsize=11)
fig.tight_layout(); fig.savefig(HERE / '01_vs_c10.png', dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 2: fragility (how much removing the column moves C10)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
w = .2
for ax, (b, rep, title) in zip(axs, PANELS):
    for i, (lab, col, get) in enumerate([('dominant_freq16 (C10)', GRAY, lambda o: o['C10']['minus_DROP']['official']['delta'])] +
                                        [(f, c, (lambda f: lambda o: o[f'REP_{f}']['minus_DROP']['official']['delta'])(f))
                                         for f, c in zip(FEATS, (BLUE, AQUA, YELLOW))]):
        v = [get(R[f'{b}|{p}|{rep}']) for p in PRMS]
        ax.bar(x + (i - 1.5) * w, v, w * .9, color=col, label=lab)
    ax.axhline(0, color=INK2, lw=.9); ax.set_xticks(x, PL); ax.set_title(title, fontsize=10)
    ax.set_ylabel('PRMScore with the column minus without it')
axs[1].set_ylim(-6, 6)
axs[1].annotate('JS_sent32 RLHFlow: −21.4 (off scale)', xy=(3.1, -5.8), xytext=(1.6, -5.2), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle='->', color=INK2, lw=.8))
for ax in axs: ax.set_axisbelow(True)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8.5, ncol=4, loc='upper center', bbox_to_anchor=(.5, .93))
fig.suptitle('How much the column in position 11 matters: the new channels are no less fragile than dominant_freq16', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, .88)); fig.savefig(HERE / '02_fragility.png', dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 3: C12 label-free prevalence curve
T = HERE / 'thresholds'
if T.exists() and list(T.glob('*_c12.json')):
    C12 = json.loads((HERE.parent / 'global_votes_c12/RESULTS.json').read_text())
    QS = (.5, .6, .7, .75, .8, .85, .9)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (b, rep, title), tp in zip(axs, PANELS, (.158, .343)):
        for p in PRMS:
            cur = C12[f'{b}|{p}|{rep}']['_curve']
            ax.plot([1 - q for q in QS], [cur[f'A|{q}']['prev'] for q in QS], '-', color=GRAY, lw=1.4, alpha=.8)
            for f, col in zip(FEATS, (BLUE, AQUA, YELLOW)):
                fp = T / f'{b}_{p}_{rep}_{f}_c12.json'
                if fp.exists():
                    cc = json.loads(fp.read_text())['A']['curve']
                    ax.plot([1 - d['q'] for d in cc], [d['prev'] for d in cc], '-', color=col, lw=1.4, alpha=.85)
        ax.plot([0, .5], [0, .5], ':', color=INK, lw=1)
        ax.axhline(tp, color=INK2, lw=.8, ls='--')
        ax.set_title(title, fontsize=10); ax.set_xlabel('share of steps each channel votes "error" (1−q)')
    axs[0].set_ylabel('estimated error rate (label-free)')
    hs = [plt.Line2D([], [], color=c, lw=2) for c in (GRAY, BLUE, AQUA, YELLOW)] + [plt.Line2D([], [], color=INK, ls=':'), plt.Line2D([], [], color=INK2, ls='--')]
    axs[0].legend(hs, ['C10 with dominant_freq16'] + [f'replaced by {f}' for f in FEATS] + ['estimate = vote rate', 'true rate'],
                  frameon=False, fontsize=8, loc='upper left')
    fig.suptitle('Global-threshold votes (C12): the estimate still follows the threshold after the replacement (one line per PRM)', fontsize=11)
    fig.tight_layout(); fig.savefig(HERE / '03_c12_curves.png', dpi=150); plt.close(fig)
print('ok')
