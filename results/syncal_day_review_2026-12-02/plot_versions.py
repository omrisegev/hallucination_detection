"""Figures for the 2026-12-02 day review, in the style of the Nov 22-25 advisor email figures.

Inputs (no inference, no new scoring):
- VERSIONS.json (this folder): Step 534 frozen predictions re-scored through its Stage 2 path, dev and test.
- results/ssl_step_threshold_v1/competitors_2026-11-25/comparison_data.json: published rows of the Nov 25 figures.
- results/ssl_step_threshold_v1/out/PRMB_PHASE2_TEST_RESULT.json: L-SML + GAP without the gate (Nov 19 test run).
Outputs: figures/fig1_processbench_context.png, fig2_prmbench_context.png, fig3_tpr_fpr_iso_prmscore.png,
fig4_versions.png.
"""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/claude-501/mpl-day-review')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIG = HERE / 'figures'
V = json.loads((HERE / 'VERSIONS.json').read_text())['cells']
PUB = json.loads((ROOT / 'results/ssl_step_threshold_v1/competitors_2026-11-25/comparison_data.json').read_text())
NOV_PRMB = json.loads((ROOT / 'results/ssl_step_threshold_v1/out/PRMB_PHASE2_TEST_RESULT.json').read_text())['full']

OURS, NOV = '#d35400', '#e3a87d'
COLORS = {'ours': OURS, 'ours_nov': NOV, 'Critic LLM': '#237a8b', 'Trained PRM': '#52699b',
          'Label-free trained PRM': '#7d5198'}
NEW = 'corrected_global_change_point'
NEW_LABEL = 'Ours, now: + corrected global score + change point'
NOV_LABEL = 'Ours, Nov 22: telemetry + SynCal (7B)'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False})


def context(bench, metric, cell, outfile, footer):
    rows = [dict(r) for r in PUB['results'] if r['benchmark'] == bench and r['category'] != 'ours']
    key = 'F1' if bench == 'ProcessBench' else 'PRMScore'
    for arm, label, cat in (('syncal_frozen', NOV_LABEL, 'ours_nov'), (NEW, NEW_LABEL, 'ours')):
        a = V[cell]['arms'][arm]
        rows.append(dict(model=label, score=a[key], category=cat, ci95=a[f'{key}_ci']))
    rows.sort(key=lambda r: r['score'], reverse=True)
    fig, ax = plt.subplots(figsize=(12.6, 10.9), dpi=180)
    fig.subplots_adjust(left=.40, right=.93, top=.86, bottom=.215)
    now = next(r for r in rows if r['category'] == 'ours')
    ax.axvline(now['score'], color=OURS, lw=1.1, alpha=.6, ls='--', zorder=0)
    for i, r in enumerate(rows):
        c = COLORS[r['category']]
        if r['category'] in ('ours', 'ours_nov'):
            lo, hi = r['ci95']
            ax.errorbar(r['score'], i, xerr=[[r['score'] - lo], [hi - r['score']]], fmt='D', color=c, capsize=4,
                        markersize=8, zorder=4)
            ax.axhspan(i - .43, i + .43, color=c, alpha=.075 if r['category'] == 'ours' else .05, zorder=0)
        else:
            ax.plot(r['score'], i, 'o', color=c, ms=6)
        bold = r['category'] in ('ours', 'ours_nov')
        ax.text(101, i, f"{r['score']:.1f}", ha='right', va='center', fontweight='bold' if bold else 'normal', color=c,
                clip_on=False)
    ax.set_yticks(range(len(rows)), [r['model'] for r in rows])
    ax.invert_yaxis()
    for t, r in zip(ax.get_yticklabels(), rows):
        if r['category'] in ('ours', 'ours_nov'):
            t.set_color(COLORS[r['category']])
            t.set_fontweight('bold')
    ax.set_xlim(0, 96)
    ax.set_xticks(range(0, 101, 20))
    ax.grid(axis='x', alpha=.17)
    ax.set_axisbelow(True)
    ax.set_xlabel(f'{metric} (higher is better)')
    fig.text(.04, .958, f'{bench}: our result in published-score context', fontsize=18, fontweight='bold')
    fig.text(.04, .923, 'Frozen 7B telemetry, synthetic threshold calibration; no task labels or PRM fine-tuning',
             fontsize=11)
    fig.text(.04, .895, 'Different evaluation populations and inference budgets; this is not a matched-run comparison.',
             fontsize=10, color='#555555')
    handles = [Line2D([0], [0], marker='D', ls='', color=OURS, label='Ours, now (95% bootstrap CI)'),
               Line2D([0], [0], marker='D', ls='', color=NOV, label='Ours, Nov 22 email'),
               *[Line2D([0], [0], marker='o', ls='', color=COLORS[k], label=k) for k in
                 ('Critic LLM', 'Trained PRM', 'Label-free trained PRM') if any(r['category'] == k for r in rows)]]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.035, .115), ncol=2, frameon=False, fontsize=10)
    fig.text(.04, .022, footer, fontsize=8.8, linespacing=1.5, color='#555555')
    fig.savefig(FIG / outfile, facecolor='white')
    plt.close(fig)


def fig_tpr_fpr():
    p = V['prmbench_test']['arms']['syncal_frozen']['pi_step']

    def prmscore(tpr, fpr):
        tp, fn, fp, tn = tpr * (1 - p), (1 - tpr) * (1 - p), fpr * p, (1 - fpr) * p
        return 50 * (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn))

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    F, T = np.meshgrid(np.linspace(40, 75, 300), np.linspace(84, 97, 300))
    cs = ax.contour(F, T, prmscore(T / 100, F / 100), levels=np.arange(62, 72, 1), colors='#8a94a3', linewidths=.8)
    ax.clabel(cs, fmt='%d', fontsize=8, inline_spacing=2)
    ng = NOV_PRMB['no_gate']
    arm = lambda k: V['prmbench_test']['arms'][k]
    pts = [('L-SML + GAP', 100 - ng['TPR_err'], 100 - ng['FPR_err'], ng['PRMScore'], '#8a94a3', 'o'),
           ('+ SynCal (Nov 22 email)', arm('syncal_frozen')['FPR_error_passed'], arm('syncal_frozen')['TPR_correct_kept'],
            arm('syncal_frozen')['PRMScore'], NOV, 'o'),
           ('+ corrected global score + change point (now)', arm(NEW)['FPR_error_passed'], arm(NEW)['TPR_correct_kept'],
            arm(NEW)['PRMScore'], OURS, 'o'),
           ('PRISM (published)', 47.13, 87.30, 68.00, '#3b5bdb', 'D'),
           ('Qwen2.5-Math-PRM-7B (published)', 69.34, 95.36, 65.50, 'black', 's')]
    for lab, f, t, s, col, mk in pts:
        ax.scatter(f, t, s=70, color=col, marker=mk, zorder=3, edgecolor='white', linewidth=.8, label=f'{lab}: {s:.1f}')
    ax.annotate('', xy=pts[2][1:3], xytext=pts[1][1:3], arrowprops=dict(arrowstyle='->', color=OURS, lw=1))
    ax.set_xlabel('FPR % (erroneous steps passed as correct; lower is better)')
    ax.set_ylabel('TPR % (correct steps kept; higher is better)')
    ax.set_title(f'PRMBench test half: TPR vs FPR with iso-PRMScore lines (step error rate {100 * p:.0f}%)', fontsize=10)
    ax.legend(fontsize=8, loc='lower right', frameon=False, title='method: PRMScore', title_fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'fig3_tpr_fpr_iso_prmscore.png', dpi=180)
    plt.close(fig)


def fig_versions():
    rows = [('syncal_change_point', '+ change-point location', OURS),
            ('corrected_global', '+ corrected global score\n(Step 534 primary)', OURS),
            (NEW, '+ corrected global score\n+ change point (now)', OURS),
            ('corrected_global_mean', 'control: corrected columns,\nplain mean instead of L-SML', '#8a94a3')]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, bench, title, xlab in ((axes[0], 'processbench', 'ProcessBench', 'F1 difference vs SynCal'),
                                   (axes[1], 'prmbench', 'PRMBench', 'PRMScore difference vs SynCal')):
        for j, (arm, label, col) in enumerate(rows):
            y = len(rows) - 1 - j
            for side, dy, filled in (('test', -.13, True), ('dev', .13, False)):
                c = V[f'{bench}_{side}']['contrasts'].get(f'{arm}_vs_syncal_frozen')
                if c is None:
                    continue
                lo, hi = c['ci']
                ax.errorbar(c['delta'], y + dy, xerr=[[c['delta'] - lo], [hi - c['delta']]], fmt='o', color=col,
                            mfc=col if filled else 'white', capsize=3, ms=7, lw=1.4 if filled else 1, zorder=3)
                if filled:
                    ax.text(hi + (.12 if bench == 'processbench' else .03), y + dy, f"{c['delta']:+.2f}", va='center',
                            fontsize=8.5, color=col, fontweight='bold')
        ax.axvline(0, color='black', lw=.8)
        if bench == 'prmbench':
            ax.axvline(-.5, color='#555', lw=.8, ls=':')
            ax.text(-.48, -.42, 'non-inferiority\nmargin -0.50', fontsize=7.5, color='#555', va='bottom')
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[1] for r in rows[::-1]], fontsize=9)
        ax.set_xlabel(xlab)
        ax.set_title(title, fontsize=11)
        ax.grid(axis='x', alpha=.17)
    axes[1].set_yticklabels([])
    handles = [Line2D([0], [0], marker='o', ls='', color=OURS, label='test half (filled)'),
               Line2D([0], [0], marker='o', ls='', color=OURS, mfc='white', label='dev half (open)')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.01, .935), frameon=False, fontsize=9, ncol=2)
    fig.suptitle('What each change adds over SynCal (paired bootstrap 95% CI; same answers; same number of opened '
                 'answers / flagged steps)', fontsize=10.5, x=.01, y=.985, ha='left')
    fig.text(.01, .01, 'Test: PB 1,705 answers / 1,419 groups; PRMBench 3,470 answers / 353 groups. Dev: PB 1,695; '
             'PRMBench 3,499. Step 534 frozen predictions; the combined arm vs SynCal is a post-hoc contrast.',
             fontsize=7.5, color='#555')
    fig.tight_layout(rect=(0, .04, 1, .88))
    fig.savefig(FIG / 'fig4_versions.png', dpi=180)
    plt.close(fig)


def main():
    context('ProcessBench', 'Macro F1', 'processbench_test', 'fig1_processbench_context.png',
            'Ours: 1,705 held-out answers (both rows); published benchmark: 3,400 answers.\n'
            'Ours, now: the same held-out half as the Nov 22 row, scored once on Dec 2 with every arm frozen; the change '
            'point and\nthe corrected score were developed on the dev half. Critic inference budgets appear in row labels.\n'
            'Sources: ProcessBench Tables 3/9; Qwen PRM Table 7; PURE Appendix C; uPRM Table 1. URLs: comparison_data.json.')
    context('PRMBench', 'PRMScore', 'prmbench_test', 'fig2_prmbench_context.png',
            'Ours: 3,092 held-out scored answers / 41,232 steps (both rows); published paper: 6,216 instances.\n'
            'Ours, now: same held-out half as the Nov 22 row, scored once on Dec 2. † o1-mini and DeepSeek-R1: 394-instance '
            'subset.\n* Skywork 7B: 65.1 in Tables 3/15; the same paper has a conflicting Table 4 entry.\n'
            'Sources: PRMBench (ACL 2025), Tables 3/15; PRISM, Table 2. URLs: comparison_data.json.')
    fig_tpr_fpr()
    fig_versions()
    print('wrote', sorted(p.name for p in FIG.iterdir()))


if __name__ == '__main__':
    main()
