"""One chart for all ranking/count variants on PRMBench (with cat34_spectral_v1), plus the spectral prevalence estimate."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text()); C = json.loads((HERE.parent / 'cat34_spectral_v1/RESULTS.json').read_text())
PRMS = [('qwen_prm_7b', 'Qwen-7B'), ('qwen_prm_72b', 'Qwen-72B'), ('pure_prm', 'PURE'), ('rlhflow_prm', 'RLHFlow')]
S = [(C, 'AUTO18+GAP', 'AUTO18 (z + raw PRM) + GAP', '#9cc3ee'), (C, 'AUTO18+SPEC18G', 'AUTO18 + spectral group count = locked recipe', '#2a78d6'),
     (C, 'CAT34+GAP', 'CAT34 (17 z + 17 raw) + GAP', '#f2a57e'), (C, 'CAT34+SPEC34G', 'CAT34 + spectral group count', '#eb6834'),
     (R, 'RAW17+GAP', 'RAW17 (raw only, no z) + GAP', '#a8e0c8'), (R, 'RAW17+SPEC17', 'RAW17 + spectral count, 17 votes', '#4cc196'),
     (R, 'RAW17+SPEC17G', 'RAW17 + spectral group count', '#118a5e')]
LO = -3.2
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw=dict(width_ratios=[3, 1.15]))
x = np.arange(len(PRMS)); w = .118
for i, (src, k, lab, col) in enumerate(S):
    d = [src[p][k]['minus_AUTO+GAP']['official'] for p, _ in PRMS]; v = np.array([e['delta'] for e in d])
    lo = np.array([e['ci'][0] for e in d]); hi = np.array([e['ci'][1] for e in d])
    xs = x + (i - 3) * w; vc = np.maximum(v, LO)
    ax.bar(xs, vc, w * .92, color=col, edgecolor=SURF, lw=1, label=lab)
    ax.errorbar(xs, vc, yerr=[np.clip(vc - np.maximum(lo, LO), 0, None), np.clip(hi - vc, 0, None)], fmt='none', ecolor=INK2, capsize=1.5, lw=.7)
    for xi, vi in zip(xs, v):
        if vi < LO:
            ax.text(xi, LO + .05, f'{vi:.1f}', ha='center', va='bottom', color=SURF, fontsize=6.5, rotation=90, fontweight='bold')
ax.axhline(0, color=INK2, lw=1)
base = ', '.join(f"{n} {C[p]['AUTO+GAP']['gap_prmscore']:.1f}" for p, n in PRMS)
ax.set_title(f'PRMBench: PRMScore minus AUTO + GAP (95% CI)\nAUTO+GAP: {base}', loc='left', color=INK, fontsize=11, pad=8)
ax.set_xticks(x, [n for _, n in PRMS]); ax.set_ylim(LO, 3.6); ax.set_ylabel('points')
ax.legend(loc='upper right', frameon=False, fontsize=8, ncol=2)
pv = [('RECIPE', 'recipe', '#2a78d6'), ('RAW17+SPEC17', 'raw, 17 votes', '#4cc196'), ('RAW17+SPEC17G', 'raw, group votes', '#118a5e')]
for i, (k, lab, col) in enumerate(pv):
    v = [R[p]['_info']['estimate'][k]['prevalence'] for p, _ in PRMS]
    bx.bar(x + (i - 1) * .26, v, .24, color=col, edgecolor=SURF, lw=1, label=lab)
tp = R[PRMS[0][0]]['_info']['true_prevalence']
bx.axhline(tp, color=INK, lw=1.2, ls='--'); bx.text(3.45, tp + .008, f'true {tp:.3f}', ha='right', color=INK, fontsize=8.5)
bx.set_title('Spectral estimate of the error rate', loc='left', color=INK, fontsize=11, pad=8)
bx.set_xticks(x, [n for _, n in PRMS], fontsize=8.5); bx.legend(loc='upper left', frameon=False, fontsize=8)
for a in (ax, bx):
    a.grid(axis='y', color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(HERE / '01_all_variants.png', dpi=150); print('ok')
