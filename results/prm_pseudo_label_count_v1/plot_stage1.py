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
    """PRMBench: arm minus frozen C4.U. ProcessBench: arm minus the PRM alone (C4.U cannot say "no error" there, F1 ~1).
    Paired bootstrap 95% CI. Hard2Verify: not estimable in Stage B (note only)."""
    panels = [('prmbench', 'C4.U (frozen)', ['NC-HW', 'NC-CONF', 'A-EB', 'PRM-raw', 'CONST'], 'frozen C4.U'),
              ('processbench', 'PRM native', ['NC-HW', 'A-EB', 'NC-HW gate + C4.U count', 'Step 527 mixture'], 'the PRM alone')]
    col = dict(ARM_COL, **{'NC-HW gate + C4.U count': YELLOW, 'Step 527 mixture': INK2})
    fig, axes = plt.subplots(2, 1, figsize=(13, 9.6))
    for ax, (b, ref, arms, refname) in zip(axes, panels):
        for i, p in enumerate(PRMS):
            c = get(S1, b, p)
            bt = {x['contrast']: x for x in c.get('bootstrap', [])}
            if 'NC-HW' not in c.get('rows', {}):
                ax.text(i, 0, 'not estimable\n(few confident PRM steps)', ha='center', va='bottom', fontsize=8, color=INK2)
            for j, a in enumerate(arms):
                x = bt.get(f'{a} - {ref}')
                if not x:
                    continue
                dx = (j - (len(arms) - 1) / 2) * .14
                ax.plot([i + dx] * 2, [x['ci_low'], x['ci_high']], color=col[a], lw=2, solid_capstyle='round')
                ax.plot(i + dx, x['delta'], 'o', ms=6.5, color=col[a], mec=SURF, mew=1.2)
            if b == 'prmbench':
                x = bt.get('NC-HW - PRM native')
                ax.plot([i + .45] * 2, [x['ci_low'], x['ci_high']], color=INK2, lw=1.2)
                ax.plot(i + .45, x['delta'], 'D', ms=5.5, color=INK2)
        from matplotlib.lines import Line2D
        h = [Line2D([], [], marker='o', ls='', color=col[a], label=a) for a in arms]
        if b == 'prmbench':
            h.append(Line2D([], [], marker='D', ls='', color=INK2, label='NC-HW minus the PRM alone'))
        ax.legend(handles=h, loc='lower left', fontsize=8, ncol=6)
        ax.axhline(0, color=INK, lw=1); ax.set_xlim(-.6, 3.7)
        ax.set_xticks(range(4)); ax.set_xticklabels([PN[p] for p in PRMS]); ax.tick_params(length=0)
        ax.grid(axis='y', color=GRID); ax.set_axisbelow(True); ax.set_ylabel(f'{UNIT[b]} difference')
        ax.set_title(f'{BN[b]}: arm minus {refname} ({UNIT[b]}), 95% paired bootstrap (psi, eta held fixed; the refit intervals for NC-HW / A-EB are in the JSON)', fontsize=10)
    axes[1].text(.0, -.2, 'Hard2Verify: no cell estimable (too few confident PRM steps for the student); reference rows only, in RESULTS_stage1.json.',
                 transform=axes[1].transAxes, fontsize=8.5, color=INK2)
    fig.subplots_adjust(hspace=.35)
    fig.suptitle('04  Does the PRM-noise-corrected count beat the references?\n' + APPX, x=.01, ha='left', fontsize=12, fontweight='bold', color=INK)
    save(fig, '04_difference_vs_reference.png')


def fig05(S1):
    """Count calibration: mean true count per predicted count (scored steps of evaluated answers), PRMBench."""
    arms = [('NC-HW', BLUE), ('A-EB', AQUA), ('C4.U (frozen)', INK2), ('PRM native', YELLOW), ('CONST', MAGENTA)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
    for ax, p in zip(axes, PRMS):
        f = HERE / 'cache' / f'prmbench__{p}__stage1.npz'
        if not f.exists():
            continue
        z = np.load(f); ev = z['ans_eval'].astype(bool) & scored_answers('prmbench', p); tc = z['true_count'][ev]
        for a, col in arms:
            k = z[f'fe__{a}'][ev]; xs = np.arange(0, 7)
            ys = [tc[np.minimum(k, 6) == v].mean() if (np.minimum(k, 6) == v).sum() >= 30 else np.nan for v in xs]
            mae = np.abs(k - tc).mean()
            ax.plot(xs, ys, '-o', color=col, lw=2, ms=5, mec=SURF, label=f'{a} (MAE {mae:.2f})')
        ax.plot([0, 6], [0, 6], ':', color=MUTED, lw=1)
        ax.set_title(f'PRMBench {PN[p]}', fontsize=10); ax.set_xlabel('flags in the answer (6 = 6+)')
        ax.grid(color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0); ax.legend(fontsize=7.5, loc='upper left')
    axes[0].set_ylabel('mean true number of errors')
    fig.suptitle('05  Count calibration: for answers given k flags, how many errors do they really have? (dotted = perfect;\n'
                 '     the 758 control answers with no scored step are excluded)  ' + APPX,
                 x=.01, ha='left', fontsize=11.5, fontweight='bold', color=INK, y=1.04)
    save(fig, '05_count_calibration.png')


def scored_answers(bench, prm):
    """Answers with at least one scored step (PRMBench's 758 error-free control answers have none; REVIEW_3 #8)."""
    z = np.load(HERE / 'cache' / f'{bench}__{prm}__stage1.npz')
    return np.asarray(z['n_scored']) > 0 if 'n_scored' in z else np.ones(len(z['ans_eval']), bool)


def fig06(S1):
    """Share of answers given no flag vs the truth. PRMBench / Hard2Verify: evaluated answers with >= 1 scored step."""
    arms = [('NC-HW', BLUE), ('A-EB', AQUA), ('C4.U (frozen)', INK2), ('PRM native', YELLOW)]
    keys = cells(); fig, ax = plt.subplots(figsize=(13, 5.4))
    for i, (b, p) in enumerate(keys):
        c = get(S1, b, p)
        if 'rows' not in c:
            continue
        if b == 'processbench':
            tr = c['truth']['no_error_share']; val = {a: c['rows'][a]['no_error_share'] for a, _ in arms if a in c['rows']}
        else:
            z = np.load(HERE / 'cache' / f'{b}__{p}__stage1.npz'); m = z['ans_eval'].astype(bool) & scored_answers(b, p)
            tr = 100 * np.mean(z['true_count'][m] == 0)
            val = {a: 100 * np.mean(z[f'fe__{a}'][m] == 0) for a, _ in arms if f'fe__{a}' in z}
        ax.plot([i - .4, i + .4], [tr, tr], color=INK, lw=2.2, label='truth' if i == 0 else None)
        for j, (a, col) in enumerate(arms):
            if a in val:
                ax.plot(i + (j - 1.5) * .17, val[a], 'o', ms=7, color=col, mec=SURF, mew=1.3, label=a if i == 0 else None)
    xaxis(ax, keys); ax.set_ylabel('% of answers with no flag')
    ax.set_title('Share of answers called error-free (ProcessBench: "no error"; others: no flag, answers with a scored step)', fontsize=10.5)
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
        if 'NC-HW' not in c.get('rows', {}):
            ax.text(.5, .5, 'not estimable\n(few confident PRM steps)', ha='center', transform=ax.transAxes, color=INK2); ax.set_title(f'ProcessBench {PN[p]}', fontsize=10); ax.axis('off'); continue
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
            ax.annotate(f"{ {'prmbench': 'PRMB', 'processbench': 'PB', 'hard2verify': 'H2V'}[b]} {PN[p]}", (tr, c0['HW'][par]), fontsize=7, color=INK2, xytext=(4, 3), textcoords='offset points')
            if par == 'b':
                ax.plot(tr, c0['r_V'], marks[b], ms=7, color=MUTED, mfc='none', mew=1.5)
        ax.plot(lim, lim, ':', color=INK2); ax.set_xlim(lim); ax.set_ylim(lim)
        band = .10 if par == 'psi' else .03
        ax.fill_between(lim, [lim[0] - band, lim[1] - band], [lim[0] + band, lim[1] + band], color=GRID, alpha=.6, lw=0)
        ax.set_xlabel(f'true {par} (labels)'); ax.set_ylabel(f'estimated {par} (no labels)'); ax.grid(color=GRID); ax.set_axisbelow(True)
        ax.set_title({'psi': 'PRM sensitivity psi (ProcessBench squares: first-error steps only)', 'b': 'cell error rate b (ProcessBench omitted: not defined)'}[par], fontsize=10)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='', color=BLUE, label='HW'), Line2D([], [], marker='o', ls='', color=ORANGE, label='CONF'),
         Line2D([], [], marker='o', ls='', color=MUTED, mfc='none', label='PRM raw vote rate (b only)'),
         Line2D([], [], marker='o', ls='', color=INK2, label='PRMBench'), Line2D([], [], marker='s', ls='', color=INK2, label='ProcessBench')]
    axes[1].legend(handles=h, fontsize=8, loc='upper left')
    fig.suptitle('09  Were the label-free estimates right? Grey band = truth-check tolerance (psi +-.10, b +-.03)',
                 x=.01, ha='left', fontsize=12, fontweight='bold', color=INK)
    save(fig, '09_estimates_vs_truth.png')


def fig10(S2):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fr = S2['fractions']
    for ax, b in zip(axes, BENCHES[:2]):   # Hard2Verify: no cell estimable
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
