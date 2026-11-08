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

# ---------------------------------------------------------------- section 1b: labels from the benchmark itself
# results/bracha_lr_r1_v1/RESULTS.json (lr_r1.py): LR on the same inputs as GSP, 20 random 50/50 problem splits,
# means over the 20 test halves. GSP = label-free, its own count; LR arms use the GAP count.
LR1 = json.loads((HERE.parents[1] / 'bracha_lr_r1_v1' / 'RESULTS.json').read_text())['cells']
def lr1(b, arm, budget, m):
    bud = 'reference (budget-independent)' if budget is None else budget
    return {p: LR1[f'{b}|{p}']['arms'][arm][bud]['mean'][m] for p in PRMS}
ARMS1b = [('GSP, no labels (its own count)', 'GSP own count', None, ORANGE, None),
          ('LR, 50 labelled answers (GAP count)', 'LR-R1 GAP', '50', BLUE, '////'),
          ('LR, all labelled answers of the pool (GAP count)', 'LR-R1 GAP', 'all', BLUE, None)]
BN1b = {'prmbench': ('PRMBench', 60, 76), 'socratic': ('Socratic-PRMBench', 50, 80)}
fig, axs = plt.subplots(2, 2, figsize=(13, 8.4))
for row, b in enumerate(('prmbench', 'socratic')):
    name, lo, hi = BN1b[b]
    for ax, (m, ylab, lo_, hi_, fmt) in zip(axs[row], (('official', f'Official metric (axis from {lo})', lo, hi, '{:.1f}'),
                                                      ('within_auc', 'Within-answer AUC (axis from 0.5)', .5, .9, '{:.3f}'))):
        grouped(ax, [(lab, lr1(b, arm, bud, m), c, h) for lab, arm, bud, c, h in ARMS1b], ylab, lo_, hi_, fmt,
                f'{name}: ' + ('official metric' if m == 'official' else 'within-answer AUC'))
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=9.5,
           bbox_to_anchor=(.5, -.02))
fig.suptitle('Labels from the benchmark itself: LR on the same inputs as GSP, against GSP without labels',
             x=.05, ha='left', fontsize=12.5, color=INK)
fig.text(.05, .935, 'Test halves, mean of 20 random splits by problem (half the problems = labelled pool, half = test). '
         'Labelled pool: ~3,100 answers on PRMBench, ~1,500 on Socratic-PRMBench.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .03, 1, .93))
save(fig, '03_lr_in_domain.png')

# Figure 3b: PRMBench TPR vs FPR (positive = a correct step, as in PRISM), all labelled answers
PRISM_PUB = (47.13, 87.30)  # PRISM Table 2, Qwen2.5-Math-PRM-7B, full PRMBench (published, not our test halves)
PTS = [('GSP, no labels (its own count)', lr1('prmbench', 'GSP own count', None, 'FPR'),
        lr1('prmbench', 'GSP own count', None, 'TPR'), ORANGE, 'o'),
       ('LR, all labels, GAP count', lr1('prmbench', 'LR-R1 GAP', 'all', 'FPR'),
        lr1('prmbench', 'LR-R1 GAP', 'all', 'TPR'), BLUE, 's'),
       ('LR, all labels, its own threshold (p > 0.5)', lr1('prmbench', 'LR-R1 p>.5', 'all', 'FPR'),
        lr1('prmbench', 'LR-R1 p>.5', 'all', 'TPR'), BLUE, '^')]
fig, axs = plt.subplots(1, 4, figsize=(15, 4.4), sharex=True, sharey=True)
for ax, p in zip(axs, PRMS):
    for lab, fpr, tpr, col, mk in PTS:
        ax.scatter([fpr[p]], [tpr[p]], s=70, marker=mk, color=col if mk != '^' else 'white', edgecolor=col,
                   linewidth=1.5, zorder=3, label=lab)
    if p == 'qwen_prm_7b':
        ax.scatter(*PRISM_PUB, s=80, marker='D', facecolor='white', edgecolor=INK, linewidth=1.5, zorder=3,
                   label='PRISM, published (full PRMBench)')
    ax.set_xlim(20, 60); ax.set_ylim(70, 94); ax.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.set_title(SHORT[p], loc='left', fontsize=11, color=INK)
    ax.set_xlabel('FPR % (errors passed; lower is better)', fontsize=9)
axs[0].set_ylabel('TPR % (correct steps kept)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.04))
fig.suptitle('PRMBench TPR vs FPR (positive = a correct step, as in the PRISM paper): '
             'LR with all labels vs GSP without labels', x=.04, ha='left', fontsize=12.5, color=INK)
fig.text(.04, .9, 'Our points: test halves, mean of 20 random splits. PRISM: its published point on the full PRMBench, '
         'Qwen-PRM-7B only.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .04, 1, .9))
save(fig, '03b_lr_tpr_fpr.png')

# ---------------------------------------------------------------- section 2: GSP (frozen id C4.U)
S2 = D['section2_prmbench']
SPLIT = json.loads((HERE / 'SPLIT_ABLATION.json').read_text())['cells']          # split_ablation.py
FIXED = json.loads((HERE.parent / 'c4u_external_v1' / 'FIXED.json').read_text())  # Step 518 fixed fits
CA = json.loads((HERE / 'COUNT_ABLATION.json').read_text())['cells']             # count_ablation.py
fx = lambda b, arm, m: {p: FIXED[f'{b}|{p}|R1']['methods'][arm][m] for p in PRMS}
sp = lambda b, arm: {p: SPLIT[f'{b}|{p}|R1'][arm]['within_auc'] for p in PRMS}

# Figure 4: inputs vs weights, within-answer AUC (ranking only)
SERIES4 = [('PRM alone', None, GRAY, None),
           ('Oct 22 fusion (Oct 22 inputs and weights; PRM placed in its own group by hand)',
            'Oct 22 fusion (PRM group by hand)', OCT, None),
           ('Oct 22 inputs + weights from the papers', 'old inputs, papers weights', BLUE, '////'),
           ('new inputs + Oct 22 weights', 'new inputs, old weights', AQUA, '////'),
           ('new inputs + weights from the papers = GSP', 'new inputs, papers weights (GSP)', ORANGE, None)]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
for ax, b, title in ((axs[0], 'prmbench', 'PRMBench'), (axs[1], 'socratic', 'Socratic-PRMBench')):
    ser = [(lab, fx(b, 'PRM+GAP', 'within_auc') if arm is None else sp(b, arm), c, h) for lab, arm, c, h in SERIES4]
    grouped(ax, ser, 'Within-answer AUC (axis from 0.5 = chance)', .5, .9, '{:.3f}', title)
    ax.tick_params(axis='x', labelsize=8.5)
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, fontsize=9,
           bbox_to_anchor=(.5, -.13))
fig.suptitle('What improved the ranking: the new inputs and the new weights, alone and together',
             x=.07, ha='left', fontsize=12.5, color=INK)
fig.text(.07, .905, 'Within-answer AUC: how well each fusion orders the steps inside an answer (the count does not '
         'change it). The two hatched bars group the signals freely, with nothing placed by hand.',
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .9))
save(fig, '04_ranking_inputs_vs_weights.png')

# Figure 5: PRMBench PRMScore
ROWS = [  # (label, method, rule-key, color, hatch)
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
save(fig, '05_prmbench_prmscore.png')

# Figure 6: PRMBench TPR vs FPR (positive = valid step, as in PRISM Table 2); PRISM = its published point
PRISM = dict(TPR=87.30, FPR=47.13, Simplicity=59.7, Soundness=71.0)  # PRISM Tables 2 and 7, Qwen2.5-Math-PRM-7B
SHORT6 = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
fig, ax = plt.subplots(figsize=(10, 5.4))
nat, gsp = fx('prmbench', 'PRM native', 'TPR'), fx('prmbench', 'C4.U', 'TPR')
natf, gspf = fx('prmbench', 'PRM native', 'FPR'), fx('prmbench', 'C4.U', 'FPR')
for p in PRMS:
    ax.annotate('', xy=(gspf[p], gsp[p]), xytext=(natf[p], nat[p]),
                arrowprops=dict(arrowstyle='->', color=GRAY, lw=1.1, shrinkA=6, shrinkB=6), zorder=2)
    ax.text(natf[p] + .6, nat[p] + .25, SHORT6[p], fontsize=9, color=INK2)
    ax.text(gspf[p] - .6, gsp[p] - .55, SHORT6[p], fontsize=9, color=INK2, ha='right')
ax.scatter([natf[p] for p in PRMS], [nat[p] for p in PRMS], s=70, color=GRAY, zorder=3, label='PRM alone, its own threshold')
ax.scatter([gspf[p] for p in PRMS], [gsp[p] for p in PRMS], s=70, color=ORANGE, zorder=3, label='GSP (no labels)')
ax.scatter([PRISM['FPR']], [PRISM['TPR']], s=90, marker='D', facecolor='white', edgecolor=INK, linewidth=1.5, zorder=3,
           label='PRISM: Qwen-7B retrained on PRM800K labels (published)')
ax.set_xlabel('FPR % (lower is better)'); ax.set_ylabel('TPR %')
ax.set_xlim(35, 88); ax.set_ylim(85, 97); ax.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
ax.legend(loc='lower right', frameon=False, fontsize=9)
ax.set_title('PRMBench TPR vs FPR (positive = a correct step, as in the PRISM paper)', loc='left', fontsize=12, color=INK)
save(fig, '06_prism_tpr_fpr.png')

# Figure 7: PRMBench category scores (official per-class PRMScore)
CATS = ['Simplicity', 'Soundness', 'Sensitivity']
cat = lambda arm, k: {p: FIXED[f'prmbench|{p}|R1']['methods'][arm]['cat'][k] for p in PRMS}
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
for ax, k in zip(axs, CATS):
    grouped(ax, [('PRM alone, its own threshold', cat('PRM native', k), GRAY, '////'),
                 ('PRM alone, GAP count', cat('PRM+GAP', k), GRAY, None),
                 ('GSP', cat('C4.U', k), ORANGE, None)], 'Category score (axis from 40)', 40, 82, '{:.1f}', k)
    ax.tick_params(axis='x', labelsize=8)
    if k in PRISM:
        w = 0.8 / 3
        ax.scatter([0 + w], [PRISM[k]], marker='D', s=60, facecolor='white', edgecolor=INK, linewidth=1.5, zorder=4)
        ax.annotate(f'PRISM {PRISM[k]:.1f}', (0 + w, PRISM[k]), xytext=(-.42, 79), fontsize=8,
                    color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=.8))
for ax in axs[1:]: ax.set_ylabel('')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=9,
           bbox_to_anchor=(.5, -.07))
fig.suptitle('PRMBench by category: GSP gains mostly on Simplicity (redundant and circular steps)',
             x=.05, ha='left', fontsize=12.5, color=INK)
fig.text(.05, .9, 'Diamond = PRISM (Qwen-7B retrained on PRM800K labels), published Table 7; '
         'the paper gives no overall Sensitivity score.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .89))
save(fig, '07_categories.png')

# ---------------------------------------------------------------- section 3: out of PRMBench (COUNT_ABLATION.json)
OBN = {'socratic': ('Socratic-PRMBench (2,995 answers)', 'official: ½(F1 valid + F1 error)', 40, 84),
       'hard2verify': ('Hard2Verify (177 answers)', 'official: harmonic mean of TPR, TNR', 0, 78)}
CROWS = [('PRM alone, GAP count', 'PRM', GRAY, None), ('Oct 22 fusion, GAP count', 'OCT22', OCT, None),
         ('GSP ranking, GAP count', 'GSP rank + GAP', BLUE, None),
         ('GSP ranking, GSP count (= GSP)', 'GSP', ORANGE, None),
         ('GSP ranking, true count (uses labels)', 'GSP rank + true count', GRAY, 'xx')]
fig, axs = plt.subplots(2, 2, figsize=(14, 8.8), gridspec_kw=dict(width_ratios=[1.75, 1]))
for row, b in enumerate(('socratic', 'hard2verify')):
    title, ylab, lo, hi = OBN[b]
    def get(arm, m, b=b):
        if arm == 'OCT22':
            return oct22(b, 'official' if m == 'official' else 'within')
        if arm == 'PRM':
            return fx(b, 'PRM+GAP', m)
        return {p: CA[f'{b}|{p}|R1'][arm][m] for p in PRMS}
    grouped(axs[row, 0], [(lab, get(arm, 'official'), c, h) for lab, arm, c, h in CROWS], ylab, lo, hi, '{:.1f}',
            f'{title}: official metric')
    grouped(axs[row, 1], [('PRM alone', get('PRM', 'within_auc'), GRAY, None),
                          ('Oct 22 fusion', get('OCT22', 'within_auc'), OCT, None),
                          ('GSP ranking', get('GSP', 'within_auc'), BLUE, None)], 'Within-answer AUC', .15, .9, '{:.3f}',
            f'{title.split(" (")[0]}: within-answer AUC')
    for ax in axs[row]:
        ax.tick_params(axis='x', labelsize=8)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False, fontsize=8.5,
           bbox_to_anchor=(.5, -.03))
fig.suptitle('Out of PRMBench: the GSP ranking beats the Oct 22 fusion but not the PRM alone; the GSP count hurts',
             x=.02, ha='left', fontsize=12.5, color=INK)
fig.text(.02, .94, 'Axes do not start at 0. PRM alone uses the better of its two score scales. '
         'Hard2Verify has 177 answers, so differences of a few points are within noise.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .93))
save(fig, '08_out_of_prmbench.png')
