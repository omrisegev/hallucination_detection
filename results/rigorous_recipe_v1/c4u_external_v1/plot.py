"""Charts for the C4.U external check. python plot.py -> 01_contrasts.png, 02_protocols.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())['cells']
BENCH = [('prmbench', 'PRMBench'), ('socratic', 'Socratic'), ('hard2verify', 'Hard2Verify')]
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PLAB = ['Qwen-7B', 'Qwen-72B', 'PURE', 'RLHFlow']
KEYS = [f'{b}|{p}|R1' for b, _ in BENCH for p in PRMS]
BLUE, GREY, INK, MUTED, GRID = '#2a78d6', '#a3a29c', '#0b0b0b', '#52514e', '#e4e3df'
ARM_COL = {'C4U': '#2a78d6', 'C10': '#eb6834', 'AUTO': '#1baf7a', 'TELE_N16': '#eda100', 'PRM': '#e87ba4'}
ARM_LAB = {'C4U': 'C4.U', 'C10': 'C10', 'AUTO': 'AUTO', 'TELE_N16': 'TELE16', 'PRM': 'PRM'}


def style(ax):
    ax.grid(axis='y', color=GRID, lw=.7); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def contrast_panel(ax, contrast, metric, title):
    x = np.arange(len(KEYS))
    for i, k in enumerate(KEYS):
        rf = R[k]['refit'][contrast][metric]; fx = R[k]['boot'][contrast]['auc' if metric == 'auc' else 'official']
        ax.plot([i - .13] * 2, fx['ci'], color=GREY, lw=2, solid_capstyle='round')
        ax.plot([i + .13] * 2, rf['refit_ci'], color=BLUE, lw=4, solid_capstyle='round')
        ax.plot([i], [rf['point']], color=INK, lw=0, marker='o', ms=4.5)
        if rf['sig_gain'] or rf['sig_loss']:
            ax.text(i + .22, rf['refit_ci'][1], 'gain' if rf['sig_gain'] else 'loss', fontsize=7.5, color=MUTED, va='bottom')
    ax.axhline(0, color=INK, lw=.8)
    for xv in (3.5, 7.5):
        ax.axvline(xv, color=GREY, ls=':', lw=1)
    style(ax); ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.set_ylabel('within-AUC difference' if metric == 'auc' else 'official-metric difference (points)', color=MUTED, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(PLAB * 3, rotation=30, ha='right', fontsize=8)
    ymin = ax.get_ylim()[0]
    for j, (_, bl) in enumerate(BENCH):
        ax.text(4 * j + 1.5, ymin, bl, ha='center', va='bottom', fontsize=8.5, color=MUTED)


PAN = [('C4.U - C10', 'official', 'C4.U − C10'), ('C4.U - AUTO+GAP', 'official', 'C4.U − AUTO+GAP'),
       ('C4.U - TELE16+GAP', 'official', 'C4.U − TELE16+GAP'), ('C4.U - PRM native', 'official', "C4.U − PRM (the PRM's own threshold)"),
       ('C4.U - PRM+GAP', 'official', 'C4.U − PRM+GAP (scale chosen with labels)'), ('C4.U - PRM+GAP', 'auc', 'C4.U − PRM+GAP, within-answer ranking')]
fig, axes = plt.subplots(3, 2, figsize=(14, 12))
for ax, (cn, m, t) in zip(axes.flat, PAN):
    contrast_panel(ax, cn, m, t)
B = R[KEYS[-1]]['refit_stability']['B']
fig.legend([Line2D([], [], color=GREY, lw=2), Line2D([], [], color=BLUE, lw=4), Line2D([], [], color=INK, lw=0, marker='o')],
           ['95% CI, fit held fixed (2,000 draws)', f'95% CI, whole pipeline refit on each of {B} draws', 'full-data difference'],
           loc='upper center', ncol=3, frameon=False, fontsize=9)
fig.text(.5, .005, 'Official metric: PRMBench PRMScore; Socratic ½(F1 valid + F1 error)×100; Hard2Verify harmonic mean of TPR and TNR ×100 '
         '(177 answers). Positive = C4.U better.', ha='center', fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, .02, 1, .965)); fig.savefig(HERE / '01_contrasts.png', dpi=130); plt.close(fig)


def arm_key(a):
    return 'PRM' if a.startswith('PRM') else a


fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
ARMS = ['C4U', 'C10', 'AUTO', 'TELE_N16', 'PRM']
wbar = .16
for j, (b, bl) in enumerate(BENCH):
    pk = 'PRISM_matched' if b == 'prmbench' else 'PRISM_matched_adapted'
    ck = 'CROP' if b == 'prmbench' else 'CROP_adapted'
    for row, (pkey, field, ylab) in enumerate(((pk, 'matchedTPR_FPR', 'FPR % at matched TPR 87.3 (lower is better)'),
                                              (ck, 'kept_alpha05', 'CROP kept % of steps at α = .05 (higher is better)'))):
        ax = axes[row, j]
        for i, p in enumerate(PRMS):
            rows = {arm_key(r['arm']): r for r in R[f'{b}|{p}|R1']['proto'][pkey]}
            for a_i, a in enumerate(ARMS):
                r = rows[a]; xpos = i + (a_i - 2) * (wbar + .02)
                ax.bar(xpos, r[field], width=wbar, color=ARM_COL[a], edgecolor='white', linewidth=1)
                if field == 'matchedTPR_FPR' and r.get('matched') is False:
                    ax.text(xpos, r[field], '×', ha='center', va='bottom', fontsize=8, color=INK)
        style(ax); ax.set_xticks(range(4)); ax.set_xticklabels(PLAB, fontsize=8.5)
        ax.set_title(f'{bl}' + ('' if b == 'prmbench' else ' (adapted protocol)'), fontsize=10, color=INK, loc='left')
        if j == 0:
            ax.set_ylabel(ylab, color=MUTED, fontsize=9)
fig.legend([Patch(color=ARM_COL[a]) for a in ARMS], [ARM_LAB[a] for a in ARMS], loc='upper center', ncol=5, frameon=False, fontsize=9)
fig.text(.5, .005, 'Labelled-access panel: both protocols set a global threshold with labels. PRISM: TPR target 87.30 on a 701-point grid '
         '(× = target not reached within 2 points). CROP: 10 seeds on PRMBench, 100 elsewhere.', ha='center', fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, .02, 1, .95)); fig.savefig(HERE / '02_protocols.png', dpi=130); plt.close(fig)
print('charts written')
