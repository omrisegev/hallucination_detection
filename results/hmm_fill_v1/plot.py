"""Chart from RESULTS.json: PRMScore minus the locked recipe (95% CI), and the EM transition estimate vs truth."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PRMS = [('qwen_prm_7b', 'Qwen-7B'), ('qwen_prm_72b', 'Qwen-72B'), ('pure_prm', 'PURE'), ('rlhflow_prm', 'RLHFlow')]
S = [('RECIPE+NAIVEFILL', 'naive fill (hard rule)', '#8a8984'), ('HMM_COUNT', 'HMM: count only (ranking unchanged)', '#9cc3ee'),
     ('HMM_RANK', 'HMM: count + ranking by smoothed probability', '#2a78d6'), ('HMM_MAP', 'HMM: flag probability > 0.5', '#1baf7a')]
LO = -4.6
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.labelcolor': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, axs = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw=dict(width_ratios=[2.2, 2.2, 1]))
x = np.arange(4); w = .2
for ax, (b, t) in zip(axs[:2], (('prmbench', 'PRMBench'), ('socratic', 'Socratic-PRMBench'))):
    for i, (k, lab, col) in enumerate(S):
        d = [R[f'{b}|{p}'][k]['minus_RECIPE']['official'] for p, _ in PRMS]; v = np.array([e['delta'] for e in d])
        xs = x + (i - 1.5) * w
        ax.bar(xs, v, w * .92, color=col, edgecolor=SURF, lw=1.2, label=lab,
               yerr=[v - [e['ci'][0] for e in d], np.array([e['ci'][1] for e in d]) - v], ecolor=INK2, capsize=1.5, error_kw=dict(lw=.7))
    ax.axhline(0, color=INK2, lw=1)
    base = ', '.join(f"{n} {R[f'{b}|{p}']['RECIPE']['gap_prmscore']:.1f}" for p, n in PRMS)
    ax.set_title(f'{t}: PRMScore minus the locked recipe\nrecipe: {base}', loc='left', color=INK, fontsize=10.5, pad=8)
    ax.set_xticks(x, [n for _, n in PRMS]); ax.set_ylim(LO, 4.2)
axs[0].set_ylabel('points'); axs[1].legend(loc='upper right', frameon=False, fontsize=8.5)
bx = axs[2]
for i, (b, lab, col) in enumerate((('prmbench', 'PRMBench', '#eb6834'), ('socratic', 'Socratic', '#7d55c7'))):
    v = [R[f'{b}|{p}']['_info']['em']['a'] for p, _ in PRMS]; ta = R[f'{b}|{PRMS[0][0]}']['_info']['true_a']
    bx.bar(x + (i - .5) * .38, v, .36, color=col, edgecolor=SURF, lw=1, label=f'{lab} (true {ta:.2f})')
    bx.plot([-.5, 3.5], [ta, ta], color=col, lw=1.2, ls='--')
bx.set_title('EM estimate of P(error | previous error)\n(dashed = from labels)', loc='left', color=INK, fontsize=10.5, pad=8)
bx.set_xticks(x, [n for _, n in PRMS], fontsize=8.5); bx.set_ylim(0, .8); bx.legend(loc='upper right', frameon=False, fontsize=8)
for a in axs:
    a.grid(axis='y', color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
    for s in ('top', 'right', 'left'):
        a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(HERE / '01_hmm_fill.png', dpi=150); print('ok')
