"""Bar charts for the 2026-11-08 advisor email, from NUMBERS.json (written by email_numbers.py). No CIs by request."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'NUMBERS.json').read_text())
# Oct 22 fusion (stored CHAIN_N16 arm) on every benchmark, same evaluated answers (parity checked in the email notes)
import csv
_R = list(csv.DictReader(open(HERE.parents[1] / 'bracha_lr_transfer_v1' / 'RESULTS.csv')))
_MET = {'prmbench': 'PRMScore_GAP', 'socratic': 'macro_f1_GAP', 'hard2verify': 'balanced_f1_GAP'}
def oct22(bench, metric):
    m = _MET[bench] if metric == 'official' else 'within_auc'
    return {r['prm']: float(r['value']) for r in _R if r['arm'] == 'CHAIN_N16' and r['metric'] == m
            and r['benchmark'] == bench and r['telemetry'] == 'backbone'}
OCT = '#52514e'
ID = json.loads((HERE / 'IN_DOMAIN_OCT22.json').read_text())['prmbench']
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
SHORT = {'qwen_prm_7b': 'Qwen-PRM-7B', 'qwen_prm_72b': 'Qwen-PRM-72B', 'pure_prm': 'PURE-PRM-7B',
         'rlhflow_prm': 'RLHFlow-PRM-8B'}
PRM_LABEL = {'qwen_prm_7b': 'Qwen2.5-Math-PRM-7B', 'qwen_prm_72b': 'Qwen2.5-Math-PRM-72B',
             'pure_prm': 'PURE-PRM-7B', 'rlhflow_prm': 'RLHFlow-PRM-8B'}
# reference palette slots 1-3 (validated all-pairs) + neutral inks
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
GRAY, LIGHT, INK, INK2, GRID = '#8f8e89', '#d9d8d3', '#0b0b0b', '#52514e', '#e6e5e0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'hatch.linewidth': 0.8})


def grouped(ax, series, metric, lo, hi, fmt, title):
    """series: list of (label, {prm: value}, color, hatch)."""
    n = len(series); w = 0.8 / n; x = np.arange(len(PRMS))
    for i, (lab, vals, col, hatch) in enumerate(series):
        v = [vals[p] for p in PRMS]
        b = ax.bar(x + (i - (n - 1) / 2) * w, v, w * 0.92, label=lab, color=col if not hatch else 'white',
                   edgecolor=col, hatch=hatch, linewidth=1.2 if hatch else 0, zorder=3)
        for r, val in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, val + (hi - lo) * .008, fmt.format(val), ha='center', va='bottom',
                    fontsize=7.5, color=INK, rotation=90)
    ax.set_xticks(x, [SHORT[p] for p in PRMS], fontsize=9.5)
    ax.set_ylim(lo, hi); ax.set_ylabel(metric); ax.set_title(title, loc='left', fontsize=11, color=INK, pad=8)
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE / name, dpi=200, bbox_inches='tight'); plt.close(fig); print('wrote', name)


BENCHES1 = ['prmbench', 'socratic', 'hard2verify']
# ---------------------------------------------------------------- section 1: Bracha's question, LR trained on PRM800K
# results/bracha_lr_transfer_r1_v1/RESULTS.json (run.py): LR trained on PRM800K (problems shared with a test set
# removed) on the same 18 inputs as GSP, applied unchanged; every arm scored on the same answers by row_metrics.
T1 = json.loads((HERE.parents[1] / 'bracha_lr_transfer_r1_v1' / 'RESULTS.json').read_text())['results']
_FX1 = json.loads((HERE.parent / 'c4u_external_v1' / 'FIXED.json').read_text())
def t1(b, arm, m):   # PRM alone = the better of its two score scales, as in every other figure (FIXED.json PRM+GAP)
    if arm == 'PRM alone + GAP':
        return {p: _FX1[f'{b}|{p}|R1']['methods']['PRM+GAP'][m] for p in PRMS}
    return {p: T1[b][p][arm][m] for p in PRMS}
ARMS1 = [('PRM alone', 'PRM alone + GAP', GRAY, None),
         ('Simple L-SML, previous version (label-free)', 'Oct 22 fusion + GAP', OCT, None),
         ('LR trained on PRM800K labels', 'LR-R1 + GAP', BLUE, None),
         ('GSP (label-free, new)', 'GSP', ORANGE, None)]
BN = {'prmbench': ('PRMBench (6,211 answers)', 'PRMScore', 50, 78),
      'socratic': ('Socratic-PRMBench (2,995 answers)', 'PRMScore (Socratic official, same formula)', 40, 80),
      'hard2verify': ('Hard2Verify (177 answers)', 'Balanced F1 (official: harmonic mean of TPR, TNR)', 0, 80)}
for key, fname in (('official', '01_official_metric.png'),):
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, b in zip(axs, BENCHES1):
        title, ylab, lo, hi = BN[b]
        if key == 'within_auc':
            lo = .1 if b == 'hard2verify' else .5
            ylab, hi = f'Within-answer AUC (axis from {lo})', .9
        grouped(ax, [(lab, t1(b, arm, key), c, h) for lab, arm, c, h in ARMS1 if all(arm in T1[b][p] for p in PRMS)],
                ylab, lo, hi, '{:.3f}' if key == 'within_auc' else '{:.1f}', title)
        ax.tick_params(axis='x', labelsize=8.5)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, fontsize=9.5,
               bbox_to_anchor=(.5, -.07))
    fig.suptitle('Weights learned from PRM800K labels vs label-free weights' +
                 (' (official metric)' if key == 'official' else ' (within-answer AUC: ranking only)'),
                 x=.05, ha='left', fontsize=12.5, color=INK)
    fig.text(.05, .905, 'All four use the same inputs. The LR is trained once per PRM on PRM800K (problems that also '
             'appear in a test set removed) and applied unchanged. Every arm except GSP uses the GAP count.',
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, .02, 1, .9))
    save(fig, fname)

# Figure 3: PRMBench TPR vs FPR (positive = a correct step, as in PRISM)
PRISM_PUB = (47.13, 87.30)  # PRISM Table 2, Qwen2.5-Math-PRM-7B, full PRMBench (published)
PTS = [('PRM alone (GAP count)', 'PRM alone + GAP', GRAY, 'o', True),
       ('Simple L-SML, previous version (GAP count)', 'Oct 22 fusion + GAP', OCT, 'o', True),
       ('LR on PRM800K (GAP count)', 'LR-R1 + GAP', BLUE, 's', True),
       ('LR on PRM800K, its own threshold (p > 0.5)', 'LR-R1 p>.5', BLUE, 's', False),
       ('GSP (its own count)', 'GSP', ORANGE, 'o', True)]
fig, axs = plt.subplots(1, 4, figsize=(16, 4.6), sharex=True, sharey=True)
for ax, p in zip(axs, PRMS):
    for lab, arm, col, mk, filled in PTS:
        ax.scatter([t1('prmbench', arm, 'FPR')[p]], [t1('prmbench', arm, 'TPR')[p]], s=75, marker=mk,
                   color=col if filled else 'white', edgecolor=col, linewidth=1.6, zorder=3, label=lab)
    if p == 'qwen_prm_7b':
        ax.scatter(*PRISM_PUB, s=85, marker='D', facecolor='white', edgecolor=INK, linewidth=1.5, zorder=3,
                   label='PRISM: Qwen-PRM-7B retrained on PRM800K (published)')
    ax.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.set_title(SHORT[p], loc='left', fontsize=11, color=INK)
    ax.set_xlabel('FPR % (errors passed; lower is better)', fontsize=9)
axs[0].set_ylabel('TPR % (correct steps kept; higher is better)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.1))
fig.suptitle('PRMBench TPR vs FPR (positive = a correct step, as in the PRISM paper)', x=.04, ha='left',
             fontsize=12.5, color=INK)
fig.text(.04, .9, 'Best corner: top left. Same evaluated answers for all our points; PRISM is its published point.',
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .03, 1, .9))
save(fig, '02_tpr_fpr.png')

# ---------------------------------------------------------------- section 2: GSP (frozen id C4.U)
S2 = D['section2_prmbench']
SPLIT = json.loads((HERE / 'SPLIT_ABLATION.json').read_text())['cells']          # split_ablation.py
FIXED = json.loads((HERE.parent / 'c4u_external_v1' / 'FIXED.json').read_text())  # Step 518 fixed fits
CA = json.loads((HERE / 'COUNT_ABLATION.json').read_text())['cells']             # count_ablation.py
fx = lambda b, arm, m: {p: FIXED[f'{b}|{p}|R1']['methods'][arm][m] for p in PRMS}
sp = lambda b, arm: {p: SPLIT[f'{b}|{p}|R1'][arm]['within_auc'] for p in PRMS}

# Figure 5: PRMBench PRMScore
ROWS = [  # (label, method, rule-key, color, hatch)
    ('PRM alone, its own threshold', 'PRM', 'native', GRAY, '////'),
    ('PRM alone, GAP count', 'PRM', 'GAP', GRAY, None),
    ('Simple L-SML (previous version), GAP count', 'CHAIN', 'GAP', INK2, None),
    ('GSP (its own count)', 'C4U', 'own_count', ORANGE, None),
    ('GSP ranking + TRUE count from labels (reference)', 'C4U', 'TRUE_COUNT', LIGHT, 'xx'),
]
fig, axs = plt.subplots(2, 2, figsize=(13, 6.4), sharex=True)
for ax, p in zip(axs.flat, PRMS):
    y = np.arange(len(ROWS))[::-1]
    for yy, (lab, m, k, col, hatch) in zip(y, ROWS):
        v = S2[p][m][k]
        ax.barh(yy, v - 50, left=50, height=.72, color=col if not hatch else 'white', edgecolor=col if col != LIGHT else GRAY,
                hatch=hatch, linewidth=1.1 if hatch else 0, zorder=3)
        bold = m == 'C4U' and k == 'own_count'
        ax.text(v + .25, yy, f'{v:.2f}', va='center', fontsize=8.5, color=INK, fontweight='bold' if bold else 'normal')
    ax.set_yticks(y, [r[0] for r in ROWS], fontsize=8.5)
    for t, r in zip(ax.get_yticklabels(), ROWS):
        if r[1] == 'C4U' and r[2] == 'own_count': t.set_fontweight('bold')
    ax.set_xlim(50, 81); ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.set_title(PRM_LABEL[p], loc='left', fontsize=11, color=INK)
    if p not in ('qwen_prm_7b', 'pure_prm'): ax.tick_params(labelleft=False)
for ax in axs[1]: ax.set_xlabel('PRMScore (official; x axis starts at 50)')
fig.suptitle('PRMBench PRMScore: GSP against the PRM alone and the previous version (simple L-SML)',
             x=.02, ha='left', fontsize=12.5, color=INK)
fig.text(.02, .935, '"xx" grey = GSP ranking with the true number of errors per answer (uses the labels): '
         'a reference, not a method.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .93))
save(fig, '04_prmbench_count.png')


# Figure 3: which part of the change from Oct 22 to GSP helps the ranking (split_ablation.py -> SPLIT_ABLATION.json).
# PRMBench, every bar read out with the SAME GAP count, so only steps 1 (inputs) and 3-4 (weights) differ.
spo = lambda arm, m: {p: SPLIT[f'prmbench|{p}|R1'][arm][m] for p in PRMS}
ARMS3 = [('Previous version as is (PRM group set by hand)', 'Oct 22 fusion (PRM group by hand)', INK2, None),
         ('Previous inputs + previous weights (free grouping)', 'old inputs, old weights', GRAY, None),
         ('Previous inputs + weights from the papers', 'old inputs, papers weights', BLUE, None),
         ('New inputs + previous weights (eigenvectors)', 'new inputs, old weights', AQUA, None),
         ('GSP: new inputs + weights from the papers', 'new inputs, papers weights (GSP)', ORANGE, None)]
fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
grouped(axs[0], [(l, spo(a, 'official'), c, h) for l, a, c, h in ARMS3], 'PRMScore (official, GAP count for all)',
        64, 74.5, '{:.1f}', 'PRMScore')
grouped(axs[1], [(l, spo(a, 'within_auc'), c, h) for l, a, c, h in ARMS3], 'Within-answer AUC (axis from 0.74)',
        .74, .87, '{:.3f}', 'Within-answer AUC (ranking only)')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=9.5,
           bbox_to_anchor=(.5, -.1))
fig.suptitle('PRMBench: what moved the ranking from the previous version to GSP - the inputs (step 1) or the weights (steps 3-4)',
             x=.04, ha='left', fontsize=12.5, color=INK)
fig.text(.04, .905, 'Every bar uses the same GAP count, so the count rule (step 5) plays no role here. '
         'The new inputs help with either weights; the weights from the papers help only on top of the new inputs.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .9))
save(fig, '03_inputs_vs_weights.png')
