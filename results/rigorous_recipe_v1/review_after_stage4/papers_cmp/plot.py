"""Three charts mirroring the papers' presentation.   python plot.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent; O = HERE / 'out'
R = json.loads((O / 'RESULTS.json').read_text())
SOC = json.loads(Path('/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/family_tail_external_v1/LITERATURE_CONTEXT.json').read_text())['socratic']
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PL = {'qwen_prm_7b': 'Qwen2.5-Math-PRM-7B', 'qwen_prm_72b': 'Qwen2.5-Math-PRM-72B', 'pure_prm': 'PURE-PRM-7B', 'rlhflow_prm': 'RLHFlow-PRM-Mistral-8B'}
# reference palette slots 1-5 in fixed order, plus marker shape as secondary encoding
STY = {'C10': ('#2a78d6', 'o'), 'C13': ('#eb6834', 's'), 'AUTO+GAP': ('#1baf7a', '^'), 'TELE16+GAP': ('#eda100', 'D'),
       'PRM native': ('#e87ba4', 'v')}
INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
PUBC = '#8a8984'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.titlecolor': INK, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False})
CATS = ['Overall', 'NR', 'NCL', 'ES', 'SC', 'DC', 'CI', 'PS', 'DR', 'MS']
PRISM_C4 = dict(zip(['Overall', 'NR', 'NCL', 'Simplicity', 'ES', 'SC', 'DC', 'CI', 'Soundness', 'PS', 'DR', 'MS', 'Sensitivity'],
                    [68.0, 53.5, 66.0, 59.7, 73.8, 67.5, 67.1, 75.6, 71.0, 62.4, 70.1, 98.7, 77.1]))
RPRM = {'Overall': 66.8, 'NR': 52.2, 'NCL': 58.2, 'PS': 61.2}


# ---------------------------------------------------------------- 1. PRMBench categories (PRMBench T3 / PRISM T7 layout)
fig, axs = plt.subplots(2, 2, figsize=(13, 8.2), sharey=True)
x = np.arange(len(CATS)); offs = np.linspace(-.3, .3, 7)
for ax, prm in zip(axs.flat, PRMS):
    r = R[f'prmbench|{prm}|R1']['methods']
    for i, (m, (col, mk)) in enumerate(STY.items()):
        v = [r[m]['prmscore'] if k == 'Overall' else r[m]['cat'][k] for k in CATS]
        ax.scatter(x + offs[i], v, s=34, color=col, marker=mk, edgecolor=SURF, linewidth=.8, zorder=3, label=m if prm == PRMS[0] else None)
    if prm == 'qwen_prm_7b':
        ax.scatter(x + offs[5], [PRISM_C4[k] for k in CATS], s=40, facecolor='none', edgecolor=PUBC, marker='o', linewidth=1.4, zorder=3,
                   label='PRISM 132k C4 (published, re-trained 7B)')
        xi = [j for j, k in enumerate(CATS) if k in RPRM]
        ax.scatter(x[xi] + offs[6], [RPRM[CATS[j]] for j in xi], s=40, facecolor='none', edgecolor=PUBC, marker='s', linewidth=1.4, zorder=3,
                   label='R-PRM-7B-DPO (published, own model; cells recorded)')
    ax.set_xticks(x, CATS); ax.set_ylim(40, 101); ax.set_title(PL[prm], loc='left', fontsize=10)
    ax.axvline(.5, color=GRID, lw=1)
for ax in axs[:, 0]:
    ax.set_ylabel('official PRMScore')
fig.legend(loc='lower center', ncol=4, frameon=False, fontsize=8.5)
fig.suptitle('PRMBench: overall and per-category PRMScore (NR/NCL = Simplicity; ES/SC/DC/CI = Soundness; PS/DR/MS = Sensitivity)\n'
             'Filled = ours, computed on all 6,211 scored answers. Hollow gray = published numbers, not reproduced (Qwen-7B panel only).',
             x=.01, ha='left', fontsize=10, color=INK)
fig.tight_layout(rect=(0, .07, 1, .93)); fig.savefig(O / '01_prmbench_categories.png', dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 2. Socratic subtypes (Socratic-PRMBench T3 layout)
SC = [(d['abbreviation'], d['pattern']) for d in SOC['categories']]
order = []
for p in ['Transformation', 'Decomposition', 'Regather', 'Deduction', 'Integration', 'Verification']:
    order += [a for a, pp in SC if pp == p]
pat_of = dict(SC); pub = {r['model']: r for r in SOC['rows']}
fig, axs = plt.subplots(2, 1, figsize=(13, 8.4), sharex=True)
xx = np.arange(len(order) + 1); labels = ['Overall'] + order; offs = np.linspace(-.3, .3, 7)
for ax, prm, pm in ((axs[0], 'qwen_prm_7b', 'Qwen2.5-Math-PRM-7B'), (axs[1], 'rlhflow_prm', 'RLHFlow-PRM-Mistral-8B')):
    r = R[f'socratic|{prm}|R0']['methods']
    for i, (m, (col, mk)) in enumerate(STY.items()):
        v = [r[m]['prmscore']] + [r[m]['cat'][a] for a in order]
        ax.scatter(xx + offs[i], v, s=30, color=col, marker=mk, edgecolor=SURF, linewidth=.8, zorder=3, label=m if prm == 'qwen_prm_7b' else None)
    pv = [pub[pm]['prmscore']] + [pub[pm]['category_prmscore'][a] for a in order]
    ax.scatter(xx + offs[5], pv, s=36, facecolor='none', edgecolor=PUBC, marker='o', linewidth=1.3, zorder=3,
               label='same PRM, published (Socratic T3)' if prm == 'qwen_prm_7b' else None)
    ov = [pub['o3-mini']['prmscore']] + [pub['o3-mini']['category_prmscore'][a] for a in order]
    ax.scatter(xx + offs[6], ov, s=36, facecolor='none', edgecolor=PUBC, marker='*', linewidth=1.0, zorder=3,
               label='o3-mini critic, published (best row)' if prm == 'qwen_prm_7b' else None)
    b = 0.5
    for p in ['Transformation', 'Decomposition', 'Regather', 'Deduction', 'Integration', 'Verification']:
        n = sum(1 for a in order if pat_of[a] == p)
        ax.axvline(b, color=GRID, lw=1); ax.text(b + n / 2, 101, p, ha='center', va='bottom', fontsize=8, color=MUTED); b += n
    ax.set_ylim(25, 100); ax.set_ylabel('PRMScore (x100)'); ax.set_title(pm, loc='left', fontsize=10, pad=14)
axs[1].set_xticks(xx, labels, fontsize=8)
fig.legend(loc='lower center', ncol=4, frameon=False, fontsize=8.5)
fig.suptitle('Socratic-PRMBench: overall and the 20 error subtypes grouped by reasoning pattern (PRMs with a published row only)\n'
             'Filled = ours (2,995 answers). Hollow gray = published, not reproduced; our native-rule replay is within 2.1 of the published PRM row on every subtype.',
             x=.01, ha='left', fontsize=10, color=INK)
fig.tight_layout(rect=(0, .06, 1, .92)); fig.savefig(O / '02_socratic_subtypes.png', dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 3. overall: paired deltas + leaderboard position
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
pairs = [('C10 - AUTO+GAP', 'C10', 'o', 'C10 − AUTO'), ('C10 - TELE16+GAP', 'C10', 'D', 'C10 − TELE16'),
         ('C13 - AUTO+GAP', 'C13', 'o', 'C13 − AUTO'), ('C13 - TELE16+GAP', 'C13', 'D', 'C13 − TELE16')]
yl, y = [], 0
for b in ('prmbench', 'socratic'):
    for prm in PRMS:
        bo = R[f'{b}|{prm}|{"R1" if b == "prmbench" else "R0"}']['boot']
        for j, (pk, mm, mk, lab) in enumerate(pairs):
            d = bo[pk]['official']; yy = y + (j - 1.5) * .17
            a1.plot(d['ci'], [yy, yy], color=STY[mm][0], lw=2, solid_capstyle='round')
            a1.scatter([d['delta']], [yy], color=STY[mm][0], marker=mk, s=26, zorder=3, edgecolor=SURF,
                       label=lab if (b, prm) == ('prmbench', PRMS[0]) else None)
        yl.append(f"{'PRMBench' if b == 'prmbench' else 'Socratic'} · {PL[prm]}"); y += 1
a1.axvline(0, color=MUTED, lw=1); a1.set_yticks(range(len(yl)), yl); a1.invert_yaxis()
a1.set_xlabel('Δ overall PRMScore, paired bootstrap 95% CI (2,000 draws, source-grouped)')
a1.set_title('Our current methods minus our historical references', loc='left', fontsize=10)
a1.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.45, -.1), ncol=4)
xs = np.arange(len(PRMS))
for i, (m, (col, mk)) in enumerate(STY.items()):
    a2.scatter(xs + (i - 2) * .12, [R[f'prmbench|{p}|R1']['methods'][m]['prmscore'] for p in PRMS], color=col, marker=mk, s=40,
               edgecolor=SURF, zorder=3, label=m)
for v, lab, dy, va in ((68.8, 'Gemini-2.0-thinking / o1-mini (critics) 68.8', .1, 'bottom'), (68.0, 'PRISM (re-trained 7B) 68.0', .02, 'bottom'),
                       (67.7, 'PathFinder-PRM-7B 67.7', -.05, 'top'), (66.8, 'R-PRM-7B-DPO, GPT-4o 66.8', -.05, 'top')):
    a2.axhline(v, color=PUBC, lw=.9, ls='--', zorder=1); a2.text(-.55, v + dy, lab, ha='left', va=va, fontsize=7, color=MUTED)
a2.set_xticks(xs, [PL[p].replace('-PRM', '\n-PRM', 1) for p in PRMS], fontsize=8); a2.set_ylim(53, 74.5); a2.set_xlim(-.6, 3.5)
a2.set_ylabel('PRMBench overall PRMScore'); a2.set_title('PRMBench overall vs published leaderboard (dashed)', loc='left', fontsize=10)
a2.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=5)
fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(O / '03_overall_contrasts_and_leaderboard.png', dpi=150); plt.close(fig)
print('ok')
