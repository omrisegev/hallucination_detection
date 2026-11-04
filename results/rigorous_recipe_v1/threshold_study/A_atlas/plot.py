"""Atlas PNGs from ATLAS.json: one PNG per benchmark x representation; rows = channels, columns = the 4 PRM cells.
Each panel: error-step vs valid-step density of the LABEL-ORIENTED channel (higher = more error-like), Youden
threshold (dashed, LABELLED). python plot.py [ATLAS.json]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
A = json.loads((HERE / (sys.argv[1] if len(sys.argv) > 1 else 'ATLAS.json')).read_text())
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
LAB = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
ERR, VAL, INK, MUTED = '#eb6834', '#2a78d6', '#1f1f1e', '#6b6a64'
REPS = [('prmbench', 'R1', 'PRMBench, per-answer z of global rank-normal (R1, C10 input)'),
        ('prmbench', 'R0', 'PRMBench, stored per-answer z (R0)'),
        ('prmbench', 'G', 'PRMBench, global rank->normal, no per-answer z (G16 + PRM)'),
        ('prmbench', 'RAW', 'PRMBench, raw scale (raw17: PRM logit + 16 raw channels)'),
        ('socratic', 'R0', 'Socratic, stored per-answer z (R0)')]

for bench, rk, title in REPS:
    keys = [f'{bench}|{p}|{rk}' for p in PRMS if f'{bench}|{p}|{rk}' in A]
    if not keys:
        continue
    chans = list(A[keys[0]].keys())
    nr, nc = len(chans), len(keys)
    fig, axs = plt.subplots(nr, nc, figsize=(3.0 * nc + 1.2, 1.25 * nr + 1.0), squeeze=False)
    for j, k in enumerate(keys):
        for i, ch in enumerate(chans):
            ax = axs[i, j]; d = A[k][ch]; h = d['hist']; e = np.array(h['edges']); mid = .5 * (e[1:] + e[:-1])
            ax.fill_between(mid, h['valid'], step='mid', color=VAL, alpha=.35, lw=0)
            ax.step(mid, h['valid'], where='mid', color=VAL, lw=1.2)
            ax.fill_between(mid, h['err'], step='mid', color=ERR, alpha=.30, lw=0)
            ax.step(mid, h['err'], where='mid', color=ERR, lw=1.2)
            ax.axvline(d['youden_t'], color=INK, ls='--', lw=1)
            flip = '' if d['sign_agree'] in (None, True) else '  C10 sign WRONG'
            ax.text(.02, .97, f"AUC {d['auc_pooled']:.2f} / within {d['auc_within']:.2f}\nq* {d['youden_q']:.2f}  J {d['J']:.2f}  "
                    f"{'bimodal' if d['bimodal'] else 'unimodal'}{flip}", transform=ax.transAxes, va='top', fontsize=6.3, color=INK)
            ax.set_yticks([]); ax.tick_params(labelsize=6, colors=MUTED)
            for s in ('top', 'right', 'left'):
                ax.spines[s].set_visible(False)
            ax.spines['bottom'].set_color(MUTED)
            if i == 0:
                ax.set_title(LAB[k.split('|')[1]], fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(ch, fontsize=7, rotation=0, ha='right', va='center', color=INK)
    fig.suptitle(f'{title}\nerror steps (orange) vs valid steps (blue), label-oriented (right = more error-like); dashed = Youden '
                 'threshold (LABELLED). q* = its quantile; J = Youden J', fontsize=10, color=INK, y=.999)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / (1.25 * nr + 1.0)))
    out = HERE / f'atlas_{bench}_{rk}.png'
    fig.savefig(out, dpi=110); plt.close(fig); print(out)
