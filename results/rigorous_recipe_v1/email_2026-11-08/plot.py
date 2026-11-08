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


# ---------------------------------------------------------------- section 1: LR trained on PRM800K
S1 = D['section1_lr_prm800k']
ARMS1 = [('PRM alone', 'PRM (GAP)', GRAY, None), ('Telemetry only, label-free L-SML', 'TELE16', AQUA, None),
         ('PRM + telemetry, label-free L-SML (sent Oct 22)', 'OCT22', OCT, None),
         ('PRM + telemetry, LR trained on PRM800K labels', 'LR (PRM800K)', ORANGE, None)]
BN = {'prmbench': 'PRMBench (6,211 answers)', 'socratic': 'Socratic-PRMBench'}
for key, ylab, lo, hi, fmt, fname in (('prmscore', 'PRMScore (official, GAP rule; axis from 50)', 50, 76, '{:.1f}', '01_lr_prmscore.png'),
                                      ('within_auc', 'Within-answer AUC (axis from 0.5 = chance)', .5, .9, '{:.3f}', '02_lr_within_auc.png')):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, b in zip(axs, ('prmbench', 'socratic')):
        val = lambda arm: oct22(b, 'official' if key == 'prmscore' else 'within') if arm == 'OCT22' else \
            {p: S1[b][p][arm][key] for p in PRMS}
        grouped(ax, [(lab, val(arm), c, h) for lab, arm, c, h in ARMS1],
                ylab if b == 'prmbench' else '', lo, hi, fmt, BN[b])
    axs[1].tick_params(labelleft=True)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(.5, -.06))
    fig.subplots_adjust(top=.84)
    fig.suptitle(('Supervised weights (LR on PRM800K) vs label-free weights, all with the GAP count, ' +
                  ('PRMScore' if key == 'prmscore' else 'within-answer AUC')), x=.07, ha='left', fontsize=12.5, color=INK)
    save(fig, fname)

# ---------------------------------------------------------------- section 1b: in-domain labels (PRMBench)
S1b = D['section1b_in_domain']
ARMS1b = [('Label-free L-SML (sent Oct 22)', 'oct22', OCT, None), ('LR, 50 labelled PRMBench answers', 'lr50', ORANGE, '////'),
          ('LR, all ~3,100 labelled PRMBench answers', 'lrall', ORANGE, None)]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, (key, ylab, lo, hi, fmt) in zip(axs, (('prmscore', 'PRMScore (official, GAP rule)', 60, 76, '{:.1f}'),
                                             ('within_auc', 'Within-answer AUC', .5, .9, '{:.3f}'))):
    kk = 'prmscore' if key == 'prmscore' else 'within'
    grouped(ax, [(lab, {p: ID[p][f'{arm}_{kk}'] for p in PRMS}, c, h) for lab, arm, c, h in ARMS1b], ylab, lo, hi, fmt,
            ('PRMScore' if key == 'prmscore' else 'Within-answer AUC') + f'  (y axis starts at {lo})')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.06))
fig.suptitle('PRMBench with in-domain labels: mean of 20 random 50/50 splits by source problem, scored on the held-out half',
             x=.07, ha='left', fontsize=12, color=INK)
save(fig, '03_lr_in_domain.png')

# ---------------------------------------------------------------- section 2: GSP (frozen id C4.U) vs the Oct 22 arms (PRMBench)
S2 = D['section2_prmbench']
ROWS = [  # (label, method, rule-key, color, hatch, group)
    ('PRM alone, its own threshold', 'PRM', 'native', GRAY, '////'),
    ('PRM alone, GAP count', 'PRM', 'GAP', GRAY, None),
    ('L-SML fusion sent Oct 22, GAP count', 'CHAIN', 'GAP', INK2, None),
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
fig.suptitle('PRMBench PRMScore: GSP against the PRM alone and the fusion sent on Oct 22',
             x=.02, ha='left', fontsize=12.5, color=INK)
fig.text(.02, .935, '"xx" grey = GSP ranking with the true number of errors per answer (uses the labels): '
         'a reference, not a method.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .93))
save(fig, '04_gsp_prmscore.png')

RANKS = [('PRM alone', 'PRM', GRAY), ('L-SML fusion sent Oct 22', 'CHAIN', INK2), ('GSP', 'C4U', ORANGE)]
fig, ax = plt.subplots(figsize=(13, 4.8))
grouped(ax, [(lab, {p: S2[p][m]['within_auc'] for p in PRMS}, c, None) for lab, m, c in RANKS], 'Within-answer AUC',
        .5, .9, '{:.3f}', 'PRMBench within-answer AUC of each ranking (y axis starts at 0.5 = chance)')
ax.legend(loc='upper center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.09))
fig.text(.125, -.1, 'How many steps are flagged does not change this metric: '
         'it only measures the order of steps inside each answer.', fontsize=8.5, color=INK2)
save(fig, '05_gsp_within_auc.png')

# ---------------------------------------------------------------- section 2b: what each change adds (PRMBench)
STEPS = [('L-SML fusion sent Oct 22 (PRM put in its own group by hand), GAP', 'CHAIN', 'GAP', LIGHT, None),
         ('raw PRM probability added: the grouping separates the PRM by itself, GAP', 'AUTO18', 'GAP', BLUE, '////'),
         ('+ weights from Parisi 2014 (within groups) and Jaffe 2015 (across groups), GAP', 'C4U', 'GAP', ORANGE, '////'),
         ('+ estimated count = GSP', 'C4U', 'own_count', ORANGE, None)]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (key, ylab, lo, hi, fmt) in zip(axs, (('prm', 'PRMScore (official; axis from 64)', 64, 74.5, '{:.2f}'),
                                             ('within_auc', 'Within-answer AUC (axis from 0.7)', .7, .88, '{:.3f}'))):
    ser = []
    for lab, m, rule, col, hatch in STEPS:
        if key == 'within_auc' and rule == 'own_count':
            continue  # the count does not change the ranking
        k = rule if key == 'prm' else 'within_auc'
        ser.append((lab, {p: S2[p][m][k] for p in PRMS}, col if col != LIGHT else GRAY, hatch))
    grouped(ax, ser, ylab, lo, hi, fmt, 'PRMScore' if key == 'prm' else 'Within-answer AUC (the count does not change it)')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.11))
fig.suptitle('PRMBench: from the Oct 22 fusion to GSP, one change at a time', x=.07, ha='left', fontsize=12.5, color=INK)
save(fig, '06_gsp_steps.png')

# ---------------------------------------------------------------- section 3: the count out of domain (COUNT_ABLATION.json)
CA = json.loads((HERE / 'COUNT_ABLATION.json').read_text())['cells']
OBN = {'socratic': ('Socratic-PRMBench (2,995 answers)', 'official: ½(F1 valid + F1 error)', 45, 82),
       'hard2verify': ('Hard2Verify (177 answers)', 'official: harmonic mean of TPR, TNR', 15, 78)}
CROWS = [('Oct 22 fusion, GAP count', 'OCT22', OCT, None), ('GSP ranking, GAP count', 'GSP rank + GAP', BLUE, None),
         ('GSP ranking, GSP count (= GSP)', 'GSP', ORANGE, None),
         ('GSP ranking, true count (uses labels)', 'GSP rank + true count', GRAY, 'xx')]
fig, axs = plt.subplots(2, 2, figsize=(13, 8.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
for row, b in enumerate(('socratic', 'hard2verify')):
    title, ylab, lo, hi = OBN[b]
    get = lambda arm, m: oct22(b, 'official' if m == 'official' else 'within') if arm == 'OCT22' else \
        {p: CA[f'{b}|{p}|R1'][arm][m] for p in PRMS}
    grouped(axs[row, 0], [(lab, get(arm, 'official'), c, h) for lab, arm, c, h in CROWS], ylab, lo, hi, '{:.1f}',
            f'{title}: official metric')
    grouped(axs[row, 1], [('Oct 22 fusion', get('OCT22', 'within_auc'), OCT, None),
                          ('GSP ranking', get('GSP', 'within_auc'), BLUE, None)], 'Within-answer AUC', .4, .9, '{:.3f}',
            f'{title.split(" (")[0]}: within-answer AUC')
    for ax in axs[row]:
        ax.tick_params(axis='x', labelsize=8)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, fontsize=9,
           bbox_to_anchor=(.5, -.03))
fig.suptitle('Out of PRMBench: the GSP ranking mostly holds, the GSP count hurts', x=.02, ha='left', fontsize=12.5, color=INK)
fig.text(.02, .94, 'Same rankings and counts on each benchmark. The count does not change within-answer AUC. '
         'Axes do not start at 0. Hard2Verify: 177 answers, so differences of a few points are within noise.',
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .93))
save(fig, '09_count_out_of_domain.png')
