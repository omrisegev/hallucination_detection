"""Figures for the 2026-11-22 advisor email. Sources: ../out/PHASE2_TEST_RESULT.json, ../out/PRMB_PHASE2_TEST_RESULT.json,
../out/HELDOUT_CALIBRATION.json."""
import json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

H = Path(__file__).resolve().parent; O = H.parent / 'out'
pb = json.load(open(O / 'PHASE2_TEST_RESULT.json'))['full']
pr = json.load(open(O / 'PRMB_PHASE2_TEST_RESULT.json'))['full']
C0, C1, C2 = '#8a94a3', '#3b5bdb', '#c2560c'

# ---------- Figure 1: test results
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
rows = [('L-SML + GAP', 'no_gate', C0), ('L-SML + GAP + answer gate (label-free)', 'ref_pihat', C1), ('L-SML + GAP + SynCal', 'C', C2)]
for ax, R, key, ttl, xl in ((axes[0], pb, 'F1', 'ProcessBench (test, 1,705 answers)', 'official F1'),
                             (axes[1], pr, 'PRMScore', 'PRMBench (test, 3,470 answers)', 'official PRMScore')):
    for i, (lab, k, col) in enumerate(rows):
        v = R[k][key]; ci = R[k][key + '_ci']
        ax.barh(i, v, color=col, height=.6)
        ax.errorbar(v, i, xerr=[[v - ci[0]], [ci[1] - v]], fmt='none', ecolor='black', capsize=3, lw=1)
        ax.text(ci[1] + (.6 if key == 'F1' else .08), i, f'{v:.1f}', va='center', fontsize=10)
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows] if ax is axes[0] else [''] * 3, fontsize=9)
    ax.set_title(ttl, fontsize=10); ax.set_xlabel(xl)
    if key == 'PRMScore': ax.set_xlim(60, 71)
    else: ax.set_xlim(0, 52)
    ax.spines[['top', 'right']].set_visible(False)
axes[1].text(70.9, 2.45, 'axis starts at 60', fontsize=8, color='#555', ha='right')
fig.tight_layout(); fig.savefig(H / 'fig1_test_results.png', dpi=180)

# ---------- Figure 2: calibration budget (held-out halves)
hd = json.load(open(O / 'HELDOUT_CALIBRATION.json'))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, b, ttl, yl in ((axes[0], 'processbench', 'ProcessBench', 'F1 gain vs label-free answer gate'),
                       (axes[1], 'prmbench', 'PRMBench', 'PRMScore gain vs L-SML + GAP')):
    rows = hd[b]['rows']; ks = [k for k in rows if k != 'all_in_half']
    x = [rows[k]['n_pairs_median'] for k in ks]; q = [rows[k]['diff_q'] for k in ks]
    ax.fill_between(x, [a[0] for a in q], [a[2] for a in q], color=C2, alpha=.18, lw=0, label='5-95% of 200 random splits')
    ax.plot(x, [a[1] for a in q], color=C2, marker='o', lw=2, label='median')
    ax.axhline(0, color='black', lw=.8)
    if b == 'processbench':
        ax.axvline(400, color=C1, lw=1, ls='--')
        ax.text(420, ax.get_ylim()[0] + .45 * (ax.get_ylim()[1] - ax.get_ylim()[0]), '400', color=C1, fontsize=9)
    ax.set_xscale('log'); ax.minorticks_off(); ax.set_xticks(x); ax.set_xticklabels([str(int(v)) for v in x], fontsize=8)
    ax.set_xlabel('corrupted answers used to calibrate'); ax.set_ylabel(yl, fontsize=9); ax.set_title(ttl, fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(fontsize=8, loc='lower right', frameon=False)
fig.tight_layout(); fig.savefig(H / 'fig2_calibration_budget.png', dpi=180)
print('ok')
