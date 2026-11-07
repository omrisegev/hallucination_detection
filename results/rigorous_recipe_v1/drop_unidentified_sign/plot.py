"""Charts for Step 515 (versions 1 and 2). python plot.py -> 01_diff_vs_c4u.png, 02_socratic_qwen7b_draws.png, 03_drop_rates.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
V = {'v1 (s fixed)': ('RESULTS.json', 'cells'), 'v2 (s refit)': ('RESULTS_refit.json', 'cells_refit')}
COL = {'v1 (s fixed)': '#4c78a8', 'v2 (s refit)': '#e45756'}
RES = {v: json.loads((HERE / f).read_text())['summary'] for v, (f, _) in V.items() if (HERE / f).exists()}
KEYS = list(next(iter(RES.values())).keys())
LAB = [k.replace('|R1', '').replace('|R0', '').replace('|', ' ').replace('_prm', '').replace('prmbench', 'PRMB').replace('socratic', 'Socr')
       for k in KEYS]

fig, ax = plt.subplots(figsize=(10, 4.2))
for i, (v, S) in enumerate(RES.items()):
    for j, k in enumerate(KEYS):
        c = S[k]['contrasts']['C4.U-D - C4.U']['prm']
        x = j + (i - .5) * .3
        ax.plot([x, x], c['refit_ci'], color=COL[v], lw=2)
        ax.plot(x, c['point'], 'o', color=COL[v], label=v if j == 0 else None)
ax.axhline(0, color='k', lw=.8); ax.set_xticks(range(len(KEYS))); ax.set_xticklabels(LAB, rotation=25, ha='right', fontsize=8)
ax.set_ylabel('PRMScore: drop arm - C4.U'); ax.set_title('Dropping members with an unidentified sign vs frozen C4.U (refit 95% CI, 1000 draws)')
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(HERE / '01_diff_vs_c4u.png', dpi=130); plt.close(fig)

key = 'socratic__qwen_prm_7b__R0.npz'
fig, ax = plt.subplots(figsize=(8, 4))
base = None
for v, (_, d) in V.items():
    if not (HERE / d / key).exists():
        continue
    z = np.load(HERE / d / key)
    if base is None:
        base = z['prm'][1:, 0]; thr = z['prm'][0, 0] - 2
        ax.hist(base, bins=60, alpha=.45, color='grey', label='C4.U (frozen)')
    ax.hist(z['prm'][1:, 1], bins=60, alpha=.45, color=COL[v], label=f'drop arm, {v}')
ax.axvline(thr, color='k', ls='--', lw=1, label='collapse threshold (C4.U full - 2)')
ax.set_xlabel('PRMScore per refit draw'); ax.set_title('Socratic Qwen-7B: refit draws'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / '02_socratic_qwen7b_draws.png', dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, len(RES), figsize=(5.5 * len(RES), 4), squeeze=False)
for ax, (v, S) in zip(axs[0], RES.items()):
    cols = sorted({c for k in KEYS for c in S[k]['drop_rate']})
    M = np.array([[S[k]['drop_rate'].get(c, 0.) for c in cols] for k in KEYS]) if cols else np.zeros((len(KEYS), 1))
    im = ax.imshow(M, vmin=0, vmax=1, cmap='Reds', aspect='auto')
    ax.set_yticks(range(len(KEYS))); ax.set_yticklabels(LAB, fontsize=8)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=30, ha='right', fontsize=8)
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            if M[a, b] > 0:
                ax.text(b, a, f'{M[a, b]:.2f}', ha='center', va='center', fontsize=7)
    ax.set_title(f'drop rate over draws, {v}', fontsize=9)
fig.colorbar(im, ax=axs[0].tolist(), shrink=.8); fig.savefig(HERE / '03_drop_rates.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print('plots written')
