"""Figures for prm_pseudo_label_count_v1 (plan: figures 01-10). Reads RESULTS_stage*.json in this folder.

    python plot.py            -> NN_*.png for every stage whose results exist
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BLUE, ORANGE, AQUA, MUTED = '#2a78d6', '#eb6834', '#1baf7a', '#a3a29d'
BENCHES = ['prmbench', 'processbench', 'hard2verify']
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
BN = {'prmbench': 'PRMBench', 'processbench': 'ProcessBench', 'hard2verify': 'Hard2Verify'}
PN = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'axes.titlelocation': 'left', 'axes.titleweight': 'bold', 'axes.titlesize': 11, 'legend.frameon': False})


def load(name):
    p = HERE / name
    return json.loads(p.read_text()) if p.exists() else None


def cells():
    return [(b, p) for b in BENCHES for p in PRMS]


def xaxis(ax, keys):
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([PN[p] for _, p in keys], fontsize=8.5)
    for i, b in enumerate(BENCHES):
        ax.text(4 * i + 1.5, -0.2, BN[b], transform=ax.get_xaxis_transform(), ha='center', color=INK, fontsize=10, fontweight='bold')
        if i:
            ax.axvline(4 * i - .5, color=GRID, lw=1)
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_xlim(-.6, len(keys) - .4)


def status_marks(ax, S0, keys, y=None):
    """Stage B verdict under each cell's tick: 'pass' (aqua) or the failed rule codes (orange)."""
    for i, k in enumerate(keys):
        c = S0['cells'][f'{k[0]}|{k[1]}']
        ok = c.get('status') == 'PASS'
        fails = [r.split()[0] for r, v in c.get('rules', {}).items() if not v] or (['few conf.'] if 'reason' in c else [])
        ax.text(i, -0.11, 'pass' if ok else ' '.join(fails), ha='center', va='top', fontsize=7.5,
                color=AQUA if ok else ORANGE, transform=ax.get_xaxis_transform())


def save(fig, name):
    fig.savefig(HERE / name, dpi=150, bbox_inches='tight'); plt.close(fig); print('wrote', name)


# ------------------------------------------------------------------------------------------ Stage B
def fig01(S0, S1=None):
    keys = cells(); fig, axes = plt.subplots(2, 1, figsize=(13, 9.5))
    for ax, par, title in ((axes[0], 'psi', 'PRM sensitivity psi = P(vote error | step is wrong)'),
                           (axes[1], 'eta', 'PRM specificity eta = P(vote OK | step is right)')):
        for j, (est, col, dx) in enumerate((('HW', BLUE, -.14), ('CONF', ORANGE, .14))):
            for i, k in enumerate(keys):
                c = S0['cells'][f'{k[0]}|{k[1]}']
                if est not in c:
                    continue
                v = c[est][par]; bt = c[f'{est}_boot'][par]
                ax.plot([i + dx] * 2, [bt['lo'], bt['hi']], color=col, lw=2, solid_capstyle='round')
                ax.plot(i + dx, v, 'o', ms=6, color=col, mec=SURF, mew=1.5, label=f'{est} (95% bootstrap)' if i == 0 else None)
            if S1:
                for i, k in enumerate(keys):
                    tr = S1['cells'].get(f'{k[0]}|{k[1]}', {}).get('true_rates')
                    if tr:
                        ax.plot(i, tr['all'][par], '_', ms=16, mew=2.2, color=INK, label='truth (labels; read after Stage C)' if i == 0 and j == 0 else None)
        ax.set_title(title); xaxis(ax, keys)
        ax.set_ylim(0, 1.05) if par == 'psi' else ax.set_ylim(.85, 1.01)
        status_marks(ax, S0, keys)
    axes[0].legend(loc='upper right', fontsize=8.5)
    fig.subplots_adjust(hspace=.45)
    fig.suptitle('01  The PRM\'s error rates, estimated without labels (two estimators)', x=.01, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    save(fig, '01_prm_error_rates.png')


def fig02(S0):
    keys = cells(); fig, axes = plt.subplots(2, 1, figsize=(13, 9.0))
    for ax, est, byk, title, col in ((axes[0], 'HW', 'HW_by_t', 'HW: cell error rate b vs the telemetry-vote threshold (s quantile .7 / .8 / .9)', BLUE),
                                     (axes[1], 'CONF', 'CONF_by_cut', 'CONF: b vs the confidence cutoff (.05 / .10 / .20)', ORANGE)):
        for i, k in enumerate(keys):
            c = S0['cells'][f'{k[0]}|{k[1]}']
            if byk not in c:
                continue
            vals = list(c[byk].values()); sd = c[f'{est}_boot']['b']['sd']; tol = max(.03, 4 * sd); mid = (max(vals) + min(vals)) / 2
            ax.add_patch(plt.Rectangle((i - .3, mid - tol / 2), .6, tol, color=GRID, lw=0))
            ax.plot([i] * 3, vals, '-', color=col, lw=1.5)
            ax.plot([i - .12, i, i + .12], vals, 'o', ms=5, color=col, mec=SURF, mew=1.2)
        ax.set_title(title, fontsize=10); xaxis(ax, keys); ax.set_ylabel('estimated b')
        status_marks(ax, S0, keys)
    fig.subplots_adjust(hspace=.45)
    axes[0].text(.01, .02, 'grey box = allowed range (S2): max(.03, 4 x bootstrap sd)', transform=axes[0].transAxes, fontsize=8, color=INK2)
    fig.suptitle('02  Stability: does the estimate move when an arbitrary setting changes?', x=.01, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    save(fig, '02_stability.png')


def fig03(S0, S1=None):
    keys = cells(); fig, ax = plt.subplots(figsize=(13, 6.0))
    for i, k in enumerate(keys):
        c = S0['cells'][f'{k[0]}|{k[1]}']
        ax.plot(i - .27, c['r_V'], 's', ms=6, color=MUTED, label='PRM vote rate (uncorrected)' if i == 0 else None)
        if 'ANCHOR' not in c:
            continue
        an = c['ANCHOR']; hi = min(an['hi'], 1.)
        ax.add_patch(plt.Rectangle((i - .38, an['lo']), .76, hi - an['lo'], color=GRID, lw=0, label='identified interval (anchor; valid only under assumption A)' if i == 0 else None))
        bt = c['HW_boot']['b']
        ax.plot([i - .09] * 2, [bt['lo'], bt['hi']], color=BLUE, lw=2)
        ax.plot(i - .09, c['HW']['b'], 'o', ms=6.5, color=BLUE, mec=SURF, mew=1.5, label='HW corrected (95% bootstrap)' if i == 0 else None)
        bc = c['CONF_boot']['b']
        ax.plot([i + .09] * 2, [bc['lo'], bc['hi']], color=ORANGE, lw=2)
        ax.plot(i + .09, c['CONF']['b'], 'o', ms=6.5, color=ORANGE, mec=SURF, mew=1.5, label='CONF corrected (95% bootstrap)' if i == 0 else None)
        if S1:
            x = S1['cells'].get(f'{k[0]}|{k[1]}', {})
            if 'c4u_prevalence' in x:
                ax.plot(i + .27, x['c4u_prevalence'], 'D', ms=5.5, color=AQUA, label='C4.U prevalence' if i == 0 else None)
            if 'true_rates' in x and k[0] != 'processbench':
                ax.plot(i, x['true_rates']['all']['b'], '_', ms=22, mew=2.4, color=INK, label='truth (labels; read after Stage C)' if i == 0 else None)
    ax.set_title('Share of erroneous steps in the cell, b: the PRM\'s raw vote rate and its noise-corrected versions')
    xaxis(ax, keys); ax.set_ylabel('share of steps'); ax.set_ylim(0, None); status_marks(ax, S0, keys)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.25), fontsize=8.5, ncol=3)
    fig.suptitle('03  How many errors are in the cell?', x=.01, ha='left', fontsize=12.5, fontweight='bold', color=INK, y=1.0)
    save(fig, '03_cell_error_rate.png')


def main():
    S0, S1 = load('RESULTS_stage0.json'), load('RESULTS_stage1.json')
    if S0:
        fig01(S0, S1); fig02(S0); fig03(S0, S1)
    if S1:
        import plot_stage1
        plot_stage1.main(S0, S1)


if __name__ == '__main__':
    main()
