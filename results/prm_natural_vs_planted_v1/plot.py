"""Charts from RESULTS.json: fig1 hit@1 per benchmark (95% CI); fig2 position-matched onset AUC per benchmark."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())['cells']
BEN = ['PRMBench', 'Socratic', 'ProcessBench', 'Hard2Verify', 'DeltaBench']
KIND = ['planted', 'planted', 'natural', 'natural', 'natural (long)']
SC = [('PRM-7B', '#257de0'), ('PRM-72B', '#f47230'), ('TELE', '#00b894')]
LAB = {'PRM-7B': 'Qwen2.5-Math-PRM-7B', 'PRM-72B': 'Qwen2.5-Math-PRM-72B', 'TELE': 'Telemetry (TELE16 L-SML, no PRM)'}


def fig(metric, ylabel, title, fname, chance=None):
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919',
                         'xtick.color': '#666666', 'ytick.color': '#666666'})
    f, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    x = np.arange(len(BEN)); w = .26
    for j, (s, col) in enumerate(SC):
        v = [next(r for r in R if r['benchmark'] == b and r['score'] == s) for b in BEN]
        y = np.array([r[metric] for r in v]); lo = np.array([r['ci'][metric][0] for r in v]); hi = np.array([r['ci'][metric][1] for r in v])
        xs = x + (j - 1) * (w + .02)
        ax.bar(xs, y, w, color=col, label=LAB[s], zorder=2)
        ax.errorbar(xs, y, yerr=[y - lo, hi - y], fmt='none', ecolor='#191919', elinewidth=1, capsize=2, zorder=3)
        for xi, yi, hh in zip(xs, y, hi):
            ax.text(xi, hh + .008, f'{yi:.2f}', ha='center', va='bottom', fontsize=7.5, color='#191919')
    if chance is not None:
        pass  # y axis starts at chance (0.5)
    ax.axvline(1.5, color='#bbbbbb', lw=1, zorder=1)
    ax.set_xticks(x, [f'{b}\n({k})' for b, k in zip(BEN, KIND)])
    ax.set_ylabel(ylabel); ax.set_title(title, loc='left', fontsize=11, color='#191919')
    ax.grid(axis='y', color='#eeeeee', zorder=0); ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc='upper right', ncol=1)
    lo_y = .5 if chance == .5 else 0
    ax.set_ylim(lo_y, 1.0 if chance == .5 else .72)
    f.tight_layout(); f.savefig(HERE / fname); plt.close(f)


fig('hit1', 'hit@1 (argmax step = first error)', 'hit@1 on wrong answers, full benchmarks, 95% CI', 'fig1_hit1.png')
fig('pm_auc', 'position-matched first-error AUC', 'Position-matched first-error AUC (axis starts at chance 0.5), 95% CI', 'fig2_pm_auc.png', chance=.5)

