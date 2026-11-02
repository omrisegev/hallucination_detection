"""Chart from RESULTS.json: PRMScore difference from GAP (same L-SML ranking) per count source and conversion."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
CONV = [('PCC', 'Rounded sum'), ('PB_MEDIAN', 'Median'), ('PB_MODE', 'Mode'), ('EF1_ANSWER', 'Expected F1\nper answer'),
        ('EPRM_GLOBAL_MIN1', 'Global threshold\n(expected PRMScore)'), ('LFDR_20', 'Local fdr 20%')]
SRC = [('SPEC8', 'Spectral, 8 voters (label-free)', '#2a78d6', 'lf'),
       ('SPEC5_TELEBLOCK', 'Spectral, TELE as one block (label-free)', '#eb6834', 'lf'),
       ('PACC_L200', 'Spectral + PACC prevalence (200 labelled answers)', '#1baf7a', 'lab'),
       ('NB_L200', 'All rates from 200 labelled answers', '#eda100', 'lab')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
fig, ax = plt.subplots(figsize=(14, 5.8)); x = np.arange(len(CONV)); w = .2
for i, (s, lab, col, kind) in enumerate(SRC):
    xs = x + (i - 1.5) * w
    if kind == 'lf':
        d = [R['sources'][s]['conv'][c]['minus_GAP'] for c, _ in CONV]
        v = np.array([e['delta'] for e in d]); lo = v - [e['ci'][0] for e in d]; hi = [e['ci'][1] for e in d] - v
        ax.bar(xs, v, w * .9, color=col, edgecolor=SURF, lw=2, label=lab, yerr=[lo, hi], ecolor=INK2, capsize=2, error_kw=dict(lw=.8))
        top = v + hi
    else:
        v = np.array([R['labelled'][s]['conv'][c]['minus_GAP'] for c, _ in CONV]); top = v
        ax.bar(xs, v, w * .9, color=col, edgecolor=SURF, lw=2, label=lab + ': mean of 20 test halves')
    for xi, vi, ti in zip(xs, v, top):
        ax.text(xi, (ti if vi >= 0 else vi) + (.04 if vi >= 0 else -.04), f'{vi:+.2f}', ha='center',
                va='bottom' if vi >= 0 else 'top', color=INK, fontsize=7.5)
ax.axhline(0, color=INK2, lw=1)
ax.text(len(CONV) - .45, .03, 'GAP on the same ranking = 0', color=INK2, fontsize=8.5, va='bottom', ha='right')
ax.set_xticks(x, [l for _, l in CONV]); ax.set_ylabel('PRMScore minus GAP (points)')
ax.set_ylim(-2.1, 1.5); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.legend(loc='lower left', frameon=False, fontsize=8.5, ncol=2)
ax.set_title('How many steps to flag: PRMScore gain over GAP, by count source and conversion '
             '(label-free bars: 95% CI; GAP = 70.97, true count = 76.15)', loc='left', color=INK, fontsize=11, pad=10)
fig.tight_layout(); fig.savefig(HERE / '01_gain_over_gap.png', dpi=150); print('ok')
