"""Stage 4 charts. python plot.py -> 01_rules_vs_a.png, 02_plugin_pred_vs_real.png, 03_reliability.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
CELLS = list(R)
LAB = [('PRMB ' if k.startswith('prmbench') else 'Soc ') + k.split('|')[1].replace('_prm', '').replace('qwen_', 'Qwen-').replace('rlhflow', 'RLHFlow').replace('pure', 'PURE') for k in CELLS]
x = np.arange(len(CELLS))

ARMS = [('b1h', 'b1 hybrid (primary)', '#2a6fdb'), ('b1d', 'b1 direct', '#7aa6ee'), ('b2', 'b2 isotonic', '#3c9d5d'),
        ('ref_oracle_b1h', 'oracle b1 hybrid (labelled)', '#bbbbbb'), ('ref_oracle_b2', 'oracle b2 (labelled)', '#777777')]
fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)
wd = .8 / len(ARMS)
for ax, cn in zip(axes, ('C10', 'C13')):
    for i, (a, lab, col) in enumerate(ARMS):
        d = np.array([R[k][cn][a]['minus_a']['official']['delta'] for k in CELLS])
        ci = np.array([R[k][cn][a]['minus_a']['official']['ci'] for k in CELLS])
        xs = x - .4 + wd * (i + .5)
        ax.bar(xs, d, wd, color=col, label=lab)
        ax.errorbar(xs, d, yerr=[d - ci[:, 0], ci[:, 1] - d], fmt='none', ecolor='k', lw=.7, capsize=1.5)
    ax.axhline(0, color='k', lw=.8); ax.axvline(3.5, color='grey', ls=':', lw=1); ax.grid(axis='y', alpha=.3)
    ax.set_ylim(-4, 7); ax.set_ylabel(f'PRMScore minus (a), {cn}'); ax.set_title(f'{cn}: decision rules vs top-k(round sum P) (95% paired bootstrap, threshold fixed)')
axes[0].legend(ncol=3, fontsize=8, loc='upper left')
axes[1].set_xticks(x); axes[1].set_xticklabels(LAB, rotation=20)
fig.tight_layout(); fig.savefig(HERE / '01_rules_vs_a.png', dpi=130); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, cn in zip(axes, ('C10', 'C13')):
    for a, col, mk in (('a', 'k', 'o'), ('b1h', '#2a6fdb', 's'), ('b1d', '#7aa6ee', '^'), ('b2', '#3c9d5d', 'D')):
        pr = [R[k][cn][a]['plug_in_pred'] for k in CELLS]; re = [R[k][cn][a]['gap_prmscore'] for k in CELLS]
        ax.scatter(pr, re, c=col, marker=mk, label=a)
    ax.plot([40, 95], [40, 95], 'k:', lw=1); ax.set_xlim(68, 92); ax.set_ylim(38, 76)
    ax.set_xlabel('PRMScore predicted by the plug-in (q as truth)'); ax.set_title(cn); ax.grid(alpha=.3)
axes[0].set_ylabel('realized PRMScore'); axes[0].legend()
fig.suptitle('The posterior is overconfident: the plug-in predicts 70-89, the realized score is 39-74')
fig.tight_layout(); fig.savefig(HERE / '02_plugin_pred_vs_real.png', dpi=130); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), sharex=True, sharey=True)
for ax, k, lab in zip(axes.ravel(), CELLS, LAB):
    for cn, ls in (('C10', '-'), ('C13', '--')):
        for src, col in (('label_rel_P', '#d9534f'), ('label_rel_qiso', '#2a6fdb')):
            b = R[k][cn]['_diag'][src]['bins']
            ax.plot([r_['mean_p'] for r_ in b], [r_['err_rate'] for r_ in b], ls, color=col, marker='.',
                    label=f"{cn} {'P' if src.endswith('P') else 'isotonic'} ECE {R[k][cn]['_diag'][src]['ece']:.2f}")
    ax.plot([0, 1], [0, 1], 'k:', lw=1); ax.set_title(lab, fontsize=9); ax.legend(fontsize=6); ax.grid(alpha=.3)
fig.supxlabel('predicted error probability (bin mean)'); fig.supylabel('observed error rate (labelled)')
fig.suptitle('Reliability of the carry posterior P and of its isotonic projection onto the ranking (10 equal-width bins)')
fig.tight_layout(); fig.savefig(HERE / '03_reliability.png', dpi=120); plt.close(fig)
