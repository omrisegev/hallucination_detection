"""Refit-bootstrap charts. python plot.py -> 01_ci_fixed_vs_refit.png, 02_stability.png, 03_vs_history.png"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
S = R['summary']; CELLS = list(S)
LAB = [('PRMB ' if k.startswith('prmbench') else 'Soc ') + k.split('|')[1].replace('_prm', '').replace('qwen_', 'Qwen-')
       .replace('rlhflow', 'RLHFlow').replace('pure', 'PURE').replace('-7b', '-7B').replace('-72b', '-72B') for k in CELLS]
x = np.arange(len(CELLS))
BLUE, GREY, INK, MUTED = '#2a78d6', '#a3a29c', '#0b0b0b', '#52514e'
B = S[CELLS[0]]['B']


def interval_panel(ax, contrast, title):
    for i, k in enumerate(CELLS):
        m = S[k]['contrasts'][contrast]['prm']
        ax.plot([i - .12] * 2, m['fixed_ci'], color=GREY, lw=2, solid_capstyle='round')
        ax.plot([i + .12] * 2, m['refit_ci'], color=BLUE, lw=4, solid_capstyle='round')
        ax.plot([i - .12, i + .12], [m['point']] * 2, color=INK, lw=0, marker='o', ms=4.5)
        if m['sig_loss'] or m['sig_gain']:
            ax.text(i + .2, m['refit_ci'][1], 'loss' if m['sig_loss'] else 'gain', fontsize=7.5, color=MUTED, va='bottom')
    ax.axhline(0, color=INK, lw=.8); ax.axvline(3.5, color=GREY, ls=':', lw=1)
    ax.grid(axis='y', color='#e4e3df', lw=.7); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, fontsize=10, color=INK, loc='left'); ax.set_ylabel('PRMScore difference', color=MUTED)


PAN = [('C4.Us - C10.EQ', 'C4.Us − C10 (primary)'), ('C10.Us - C10.EQ', 'C10.Us − C10'),
       ('C4.U - C10.EQ', 'C4.U − C10'), ('C4.EQ - C10.EQ', 'C4 (equal mean) − C10'),
       ('C4.Us - C4.EQ', 'C4.Us − C4 (Parisi weights vs equal mean)'), ('C4.U - C4.Us', 'C4.U − C4.Us (weighted vote)')]
fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True)
for ax, (cn, t) in zip(axes.flat, PAN):
    interval_panel(ax, cn, t)
for ax in axes[-1]:
    ax.set_xticks(x); ax.set_xticklabels(LAB, rotation=25, ha='right', fontsize=8.5)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=GREY, lw=2), Line2D([], [], color=BLUE, lw=4), Line2D([], [], color=INK, lw=0, marker='o')],
           ['95% CI, fit held fixed (as in Steps 495-512)', f'95% CI, whole pipeline refit on each of {B} draws', 'full-data difference'],
           loc='upper center', ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, .965)); fig.savefig(HERE / '01_ci_fixed_vs_refit.png', dpi=130); plt.close(fig)

d = os.environ.get('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
names = [str(n)[4:] for n in np.load(Path(d) / 'auto_raw_plus_z_bundle/inputs/INPUTS_qwen_prm_7b.npz')['names34'][18:34]]
COLS = ['z(PRM)', 'PRM p'] + names
flip = np.array([S[k]['stability']['c10_flip_rate'] for k in CELLS])
dis = 1 - np.array([S[k]['stability']['c4_sign_agree'] for k in CELLS])
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
for ax, M_, title, key in ((axes[0], flip, 'C10: share of draws in which the column is flipped', 'c10_flip_full'),
                           (axes[1], dis, 'C4: share of draws whose sign differs from the full-data sign', None)):
    im = ax.imshow(M_, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i, k in enumerate(CELLS):
        for j in range(M_.shape[1]):
            if M_[i, j] >= .05:
                ax.text(j, i, f'{M_[i, j]:.2f}', ha='center', va='center', fontsize=6.5, color='white' if M_[i, j] > .55 else INK)
        if key:
            for j in S[k]['stability'][key]:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=INK, lw=1.4))
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, rotation=60, ha='right', fontsize=7.5)
    ax.set_title(title, fontsize=10, loc='left', color=INK)
axes[0].set_yticks(x); axes[0].set_yticklabels(LAB, fontsize=8.5)
cb = fig.colorbar(im, ax=axes, fraction=.02, pad=.01); cb.set_label('share of draws', color=MUTED)
fig.text(.01, -.08, 'Black frame: column flipped by C10 on the full data. Columns 0-1 (PRM) are never reoriented.', fontsize=8, color=MUTED)
fig.savefig(HERE / '02_stability.png', dpi=130, bbox_inches='tight'); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, ref, t in ((axes[0], 'AUTO+GAP', 'minus AUTO+GAP (historical, refit too)'), (axes[1], 'TELE16+GAP', 'minus TELE16+GAP (historical, refit too)')):
    for arm, off_, col in (('C10.EQ', -.22, BLUE), ('C4.Us', 0, '#eb6834'), ('C4.U', .22, '#1baf7a')):
        for i, k in enumerate(CELLS):
            m = S[k]['contrasts'][f'{arm} - {ref}']['prm']
            ax.plot([i + off_] * 2, m['refit_ci'], color=col, lw=4, solid_capstyle='round', label=arm.replace('.EQ', '') if i == 0 else None)
            ax.plot(i + off_, m['point'], color=INK, marker='o', ms=3.5, lw=0)
    ax.axhline(0, color=INK, lw=.8); ax.axvline(3.5, color=GREY, ls=':', lw=1)
    ax.grid(axis='y', color='#e4e3df', lw=.7); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_xticks(x); ax.set_xticklabels(LAB, rotation=25, ha='right', fontsize=8.5); ax.set_title(t, fontsize=10, loc='left')
axes[0].set_ylabel('PRMScore difference (refit 95% CI)', color=MUTED); axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(HERE / '03_vs_history.png', dpi=130); plt.close(fig)
print('ok')
