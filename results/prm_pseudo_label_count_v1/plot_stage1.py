"""Figures 04-09 (Stage C) and 10 (Stage D). Called from plot.py; reads RESULTS_stage1.json / RESULTS_stage2.json and
cache/<cell>__stage1.npz."""
import json

import matplotlib.pyplot as plt
import numpy as np

from plot import (AQUA, BENCHES, BLUE, BN, GRID, HERE, INK, INK2, MUTED, ORANGE, PN, PRMS, SURF, cells, save,
                  status_marks, xaxis)

YELLOW, MAGENTA = '#eda100', '#e87ba4'
ARM_COL = {'NC-HW': BLUE, 'NC-CONF': ORANGE, 'A-EB': AQUA, 'PRM-raw': YELLOW, 'CONST': MAGENTA}
UNIT = {'prmbench': 'PRMScore', 'processbench': 'average F1', 'hard2verify': 'official metric'}
APPX = 'Appendix: every cell FAILED the label-free diagnostics (Stage B); none is eligible for adoption.'


def get(S1, b, p):
    return S1['cells'].get(f'{b}|{p}', {})


def fig04(S0, S1):
    """Difference from frozen C4.U (and NC-HW vs the PRM alone), paired bootstrap 95% CI, per cell."""
    arms = ['NC-HW', 'NC-CONF', 'A-EB', 'PRM-raw', 'CONST']
    fig, axes = plt.subplots(3, 1, figsize=(13, 12.5))
    for ax, b in zip(axes, BENCHES):
        for i, p in enumerate(PRMS):
            c = get(S1, b, p)
            if 'bootstrap' not in c:
                ax.text(i, 0, 'not estimable\n(Stage B: few confident steps)', ha='center', va='center', fontsize=8, color=INK2)
                continue
            bt = {x['contrast']: x for x in c['bootstrap']}
            for j, a in enumerate(arms):
                x = bt.get(f'{a} - C4.U (frozen)')
                if not x:
                    continue
                dx = (j - 2) * .13
                ax.plot([i + dx] * 2, [x['ci_low'], x['ci_high']], color=ARM_COL[a], lw=2, solid_capstyle='round')
                ax.plot(i + dx, x['delta'], 'o', ms=6, color=ARM_COL[a], mec=SURF, mew=1.2, label=a if i == 0 or (b == 'processbench' and i == 0) else None)
            x = bt.get('NC-HW - PRM native')
            if x:
                ax.plot(i + .42, x['delta'], 'D', ms=5, color=INK2, label='NC-HW minus PRM alone' if i == 0 else None)
                ax.plot([i + .42] * 2, [x['ci_low'], x['ci_high']], color=INK2, lw=1.2)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(4)); ax.set_xticklabels([PN[p] for p in PRMS]); ax.tick_params(length=0)
        ax.grid(axis='y', color=GRID); ax.set_axisbelow(True); ax.set_ylabel(f'{UNIT[b]} difference')
        ax.set_title(f'{BN[b]}: arm minus frozen C4.U ({UNIT[b]}), 95% paired bootstrap')
        ax.legend(loc='lower left', fontsize=8, ncol=6)
    fig.subplots_adjust(hspace=.38)
    fig.suptitle('04  Does the PRM-noise-corrected count beat frozen C4.U?\n' + APPX, x=.01, ha='left', fontsize=12, fontweight='bold', color=INK)
    save(fig, '04_difference_vs_c4u.png')


def fig05(S1):
    """Count calibration: mean true count per predicted count (scored steps of evaluated answers), PRMBench."""
    arms = [('NC-HW', BLUE), ('A-EB', AQUA), ('C4.U (frozen)', INK2), ('PRM native', YELLOW)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
    for ax, p in zip(axes, PRMS):
        f = HERE / 'cache' / f'prmbench__{p}__stage1.npz'
        if not f.exists():
            continue
        z = np.load(f); ev = z['ans_eval'].astype(bool); tc = z['true_count'][ev]
        for a, col in arms:
            k = z[f'fe__{a}'][ev]; xs = np.arange(0, 7)
            ys = [tc[np.minimum(k, 6) == v].mean() if (np.minimum(k, 6) == v).sum() >= 30 else np.nan for v in xs]
            mae = np.abs(k - tc).mean()
            ax.plot(xs, ys, '-o', color=col, lw=2, ms=5, mec=SURF, label=f'{a} (MAE {mae:.2f})')
        ax.plot([0, 6], [0, 6], ':', color=MUTED, lw=1)
        ax.set_title(f'PRMBench {PN[p]}', fontsize=10); ax.set_xlabel('flags in the answer (6 = 6+)')
        ax.grid(color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0); ax.legend(fontsize=7.5, loc='upper left')
    axes[0].set_ylabel('mean true number of errors')
    fig.suptitle('05  Count calibration: for answers given k flags, how many errors do they really have? (dotted = perfect)\n' + APPX,
                 x=.01, ha='left', fontsize=11.5, fontweight='bold', color=INK, y=1.04)
    save(fig, '05_count_calibration.png')


def fig06(S1):
    """Share of answers given no flag vs the truth."""
    arms = [('NC-HW', BLUE), ('A-EB', AQUA), ('C4.U (frozen)', INK2), ('PRM native', YELLOW)]
    keys = cells(); fig, ax = plt.subplots(figsize=(13, 5.4))
    for i, (b, p) in enumerate(keys):
        c = get(S1, b, p)
        if 'rows' not in c:
            continue
        key = 'no_error_share' if b == 'processbench' else 'no_flag_share'
        tr = c['truth']['no_error_share' if b == 'processbench' else 'no_flag_share']
        ax.plot([i - .4, i + .4], [tr, tr], color=INK, lw=2.2, label='truth' if i == 0 else None)
        for j, (a, col) in enumerate(arms):
            if a in c['rows']:
                ax.plot(i + (j - 1.5) * .17, c['rows'][a][key], 'o', ms=7, color=col, mec=SURF, mew=1.3, label=a if i == 0 else None)
    xaxis(ax, keys); ax.set_ylabel('% of answers with no flag')
    ax.set_title('Share of answers the method calls error-free (ProcessBench: "no error"; others: no flag on scored steps)')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.2), ncol=5, fontsize=8.5)
    fig.suptitle('06  Can the count say "no error" at the right rate?\n' + APPX, x=.01, ha='left', fontsize=12, fontweight='bold', color=INK, y=1.04)
    save(fig, '06_no_error_share.png')


def fig07(S1):
    """ProcessBench: where the predicted first error lands on erroneous answers."""
    arms = ['PRM native', 'C4.U (frozen)', 'NC-HW', 'NC-HW gate + C4.U count', 'ORACLE']
    parts = [('exact', AQUA), ('early', ORANGE), ('late', YELLOW), ('said_no_error_on_erroneous', MUTED)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.8), sharey=True)
    for ax, p in zip(axes, PRMS):
        c = get(S1, 'processbench', p)
        if 'rows' not in c:
            ax.text(.5, .5, 'not estimable', ha='center', transform=ax.transAxes, color=INK2); ax.set_title(f'ProcessBench {PN[p]}', fontsize=10); continue
        for i, a in enumerate(arms):
            r = c['rows'][a]; left = 0
            for k, col in parts:
                ax.barh(i, r[k], left=left, color=col, height=.62, edgecolor=SURF, lw=2, label=k.replace('_on_erroneous', '').replace('_', ' ') if i == 0 else None)
                left += r[k]
            ax.text(101, i, f"F1 {r['avg_f1']:.1f}", va='center', fontsize=8, color=INK)
        ax.set_yticks(range(len(arms))); ax.set_yticklabels(arms, fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 118)
        ax.set_title(f'ProcessBench {PN[p]}', fontsize=10); ax.tick_params(length=0); ax.set_xlabel('% of erroneous answers')
    axes[0].legend(loc='upper center', bbox_to_anchor=(2.2, -.18), ncol=4, fontsize=8.5)
    fig.suptitle('07  ProcessBench: where does the predicted first error land?\n' + APPX, x=.01, ha='left', fontsize=12, fontweight='bold', color=INK, y=1.05)
    save(fig, '07_processbench_landing.png')


def fig08(S1):
    """PRMBench categories: NC-HW minus frozen C4.U (diverging)."""
    cats = None; M = []
    for p in PRMS:
        c = get(S1, 'prmbench', p)
        a, b = c['rows']['NC-HW']['cat'], c['rows']['C4.U (frozen)']['cat']
        cats = cats or list(a); M.append([a[k] - b[k] for k in cats])
    M = np.array(M); lim = np.abs(M).max()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('div', [ORANGE, '#f4f3f0', BLUE])
    fig, ax = plt.subplots(figsize=(13, 3.6))
    im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=8, color=INK)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=8.5); ax.set_yticks(range(4)); ax.set_yticklabels([PN[p] for p in PRMS])
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    fig.colorbar(im, ax=ax, fraction=.02, label='NC-HW minus C4.U')
    fig.suptitle('08  PRMBench by error category: NC-HW minus frozen C4.U (blue = NC-HW better)\n' + APPX, x=.01, ha='left', fontsize=11.5, fontweight='bold', color=INK, y=1.08)
    save(fig, '08_prmbench_categories.png')


def fig09(S0, S1):
    """Validity: estimated vs true psi and b (truth read only after Stage C)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    marks = {'prmbench': 'o', 'processbench': 's', 'hard2verify': '^'}
    for ax, par, lim in ((axes[0], 'psi', (0, 1.02)), (axes[1], 'b', (0, .45))):
        for (b, p) in cells():
            c0 = S0['cells'][f'{b}|{p}']; c1 = get(S1, b, p)
            if 'HW' not in c0 or 'true_rates' not in c1 or (par == 'b' and b == 'processbench'):
                continue
            tr = c1['true_rates']['all'][par]
            for est, col in (('HW', BLUE), ('CONF', ORANGE)):
                ax.plot(tr, c0[est][par], marks[b], ms=8, color=col, mec=SURF, mew=1.2)
            ax.annotate(f'{BN[b][:5]} {PN[p]}', (tr, c0['HW'][par]), fontsize=7, color=INK2, xytext=(4, 3), textcoords='offset points')
            if par == 'b':
                ax.plot(tr, c0['r_V'], marks[b], ms=7, color=MUTED, mfc='none', mew=1.5)
        ax.plot(lim, lim, ':', color=INK2); ax.set_xlim(lim); ax.set_ylim(lim)
        band = .10 if par == 'psi' else .03
        ax.fill_between(lim, [lim[0] - band, lim[1] - band], [lim[0] + band, lim[1] + band], color=GRID, alpha=.6, lw=0)
        ax.set_xlabel(f'true {par} (labels)'); ax.set_ylabel(f'estimated {par} (no labels)'); ax.grid(color=GRID); ax.set_axisbelow(True)
        ax.set_title({'psi': 'PRM sensitivity psi', 'b': 'cell error rate b (ProcessBench omitted: not defined)'}[par], fontsize=10)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='', color=BLUE, label='HW'), Line2D([], [], marker='o', ls='', color=ORANGE, label='CONF'),
         Line2D([], [], marker='o', ls='', color=MUTED, mfc='none', label='PRM raw vote rate (b only)'),
         Line2D([], [], marker='o', ls='', color=INK2, label='PRMBench'), Line2D([], [], marker='s', ls='', color=INK2, label='ProcessBench')]
    axes[1].legend(handles=h, fontsize=8, loc='upper left')
    fig.suptitle('09  Were the label-free estimates right? Grey band = truth-check tolerance (psi +-.10, b +-.03)',
                 x=.01, ha='left', fontsize=12, fontweight='bold', color=INK)
    save(fig, '09_estimates_vs_truth.png')


def fig10(S2):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fr = S2['fractions']
    for ax, b in zip(axes, BENCHES):
        for p, col in zip(PRMS, (BLUE, ORANGE, AQUA, YELLOW)):
            c = S2['cells'].get(f'{b}|{p}')
            if not c or 'curve' not in c:
                continue
            m = [np.mean(c['curve'][str(f)]) if c['curve'][str(f)] else np.nan for f in fr]
            lo = [np.min(c['curve'][str(f)]) if c['curve'][str(f)] else np.nan for f in fr]
            hi = [np.max(c['curve'][str(f)]) if c['curve'][str(f)] else np.nan for f in fr]
            ax.fill_between(fr, lo, hi, color=col, alpha=.15, lw=0)
            ax.plot(fr, m, '-o', color=col, ms=5, mec=SURF, label=PN[p])
            if 'full_ci' in c:
                ax.errorbar(1.0, c['full'], yerr=[[c['full'] - c['full_ci']['lo']], [c['full_ci']['hi'] - c['full']]], color=col, capsize=0, lw=1.2)
        ax.set_xscale('log'); ax.set_xticks(fr); ax.set_xticklabels([f'{int(100 * f)}%' for f in fr])
        ax.set_title(f'{BN[b]}: NC-HW {UNIT[b]}', fontsize=10); ax.grid(color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
        ax.set_xlabel('share of the cell used to fit'); ax.legend(fontsize=8)
    fig.suptitle('10  How much of the cell is needed? (band = range over 5 seeds; bar at 100% = full-data 95% CI)\n' + APPX,
                 x=.01, ha='left', fontsize=11.5, fontweight='bold', color=INK, y=1.05)
    save(fig, '10_limited_data.png')


def main(S0, S1):
    fig04(S0, S1); fig05(S1); fig06(S1); fig07(S1); fig08(S1); fig09(S0, S1)
    S2 = HERE / 'RESULTS_stage2.json'
    if S2.exists():
        fig10(json.loads(S2.read_text()))
