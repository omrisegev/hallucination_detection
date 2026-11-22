"""Figures 3-4 for the advisor email (2026-11-23).
Fig 3: PRMBench TPR vs FPR (PRISM convention: positive = correct step) with iso-PRMScore lines at the test step-error
rate p = 0.160. PRMScore = 50 * (F1 of correct steps + F1 of erroneous steps), pooled; given p it is a function of
(TPR, FPR) only. Our points: ../out/PRMB_PHASE2_TEST_RESULT.json (test half). PRISM and Qwen2.5-Math-PRM-7B: PRISM
paper Table 2 (published, full PRMBench).
Fig 4: competitor comparison. Sources: ../out/PHASE2_TEST_RESULT.json, ../out/PRMB_PHASE2_TEST_RESULT.json,
../out/CROP_COMPARE.json; uPRM (arXiv 2605.10158) and PRISM (arXiv 2606.09078) as published."""
import json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

H = Path(__file__).resolve().parent; O = H.parent / 'out'
P_STEP = 0.1600941016686069
OURS, OTHER, LAB, GRAY = '#c2560c', '#3b5bdb', '#2b8a6e', '#8a94a3'


def prmscore(tpr, fpr, p=P_STEP):
    tp, fn, fp, tn = tpr * (1 - p), (1 - tpr) * (1 - p), fpr * p, (1 - fpr) * p
    return 50 * (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn))


pr = json.load(open(O / 'PRMB_PHASE2_TEST_RESULT.json'))['full']
pt = lambda k: (100 - pr[k]['TPR_err'], 100 - pr[k]['FPR_err'], pr[k]['PRMScore'])   # (FPR, TPR, score)

# ---------------- Figure 3
fig, ax = plt.subplots(figsize=(7.2, 5.0))
F, T = np.meshgrid(np.linspace(40, 75, 300), np.linspace(84, 97, 300))
Z = prmscore(T / 100, F / 100)
cs = ax.contour(F, T, Z, levels=np.arange(62, 72, 1), colors=GRAY, linewidths=.8)
ax.clabel(cs, fmt='%d', fontsize=8, inline_spacing=2)
pts = [('L-SML + GAP', *pt('no_gate'), GRAY, 'o'),
       ('L-SML + GAP + SynCal (ours)', *pt('C'), OURS, 'o'),
       ('PRISM (published)', 47.13, 87.30, 68.00, OTHER, 'D'),
       ('Qwen2.5-Math-PRM-7B (published)', 69.34, 95.36, 65.50, 'black', 's')]
for lab, f, t, s, col, mk in pts:
    ax.scatter(f, t, s=70, color=col, marker=mk, zorder=3, edgecolor='white', linewidth=.8, label=f'{lab}: {s:.1f}')
ax.set_xlabel('FPR % (erroneous steps passed as correct; lower is better)')
ax.set_ylabel('TPR % (correct steps kept; higher is better)')
ax.set_title('PRMBench: TPR vs FPR with iso-PRMScore lines (step error rate 16%)', fontsize=10)
ax.legend(fontsize=8, loc='lower right', frameon=False, title='method: PRMScore', title_fontsize=8)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(H / 'fig3_tpr_fpr_iso_prmscore.png', dpi=180)

# ---------------- Figure 4
pb = json.load(open(O / 'PHASE2_TEST_RESULT.json'))['full']
cr = json.load(open(O / 'CROP_COMPARE.json'))['processbench']['rows']
crop_matched = [v for k, v in cr.items() if k.startswith('CROP') and v['alpha'] not in (0.05, 0.1, 0.2)][0]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
rowsA = [('uPRM, trained 14B PRM (no labels)', 48.4, OTHER),
         ('uPRM paper: untrained LLM judge (no labels)', 37.2, GRAY),
         ('CROP calibration on our score (labels)', crop_matched['F1'], LAB),
         ('L-SML + GAP + SynCal (ours, no labels)', pb['C']['F1'], OURS),
         ('L-SML + GAP + answer gate (no labels)', pb['ref_pihat']['F1'], GRAY)]
rowsB = [('PRISM, retrained PRM-7B (human labels)', 68.00, OTHER),
         ('Qwen2.5-Math-PRM-7B (supervised PRM)', 65.50, 'black'),
         ('L-SML + GAP + SynCal (ours, no labels)', pr['C']['PRMScore'], OURS),
         ('L-SML + GAP (no labels)', pr['no_gate']['PRMScore'], GRAY)]
for ax, rows, ttl, xl, lim in ((axes[0], rowsA, 'ProcessBench', 'average F1', (0, 55)),
                               (axes[1], rowsB, 'PRMBench', 'PRMScore', (60, 70))):
    for i, (lab, v, col) in enumerate(rows[::-1]):
        ax.barh(i, v - lim[0], left=lim[0], color=col, height=.6)
        ax.text(v + (lim[1] - lim[0]) * .01, i, f'{v:.1f}', va='center', fontsize=9)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5)
    ax.set_xlim(*lim); ax.set_xlabel(xl); ax.set_title(ttl, fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
axes[1].text(69.9, -.95, 'axis starts at 60', fontsize=7.5, color='#555', ha='right')
fig.text(.01, .01, 'Ours: test half (PB 1,705 / PRMBench 3,470 answers), Qwen2.5-Math-7B telemetry. uPRM, PRISM, Qwen-PRM: published numbers on the full benchmark.', fontsize=7.5, color='#555')
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(H / 'fig4_competitors.png', dpi=180)
print('ok', crop_matched)
