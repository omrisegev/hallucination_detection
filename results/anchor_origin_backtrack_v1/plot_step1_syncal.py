"""Figures for step 1 with SynCal-corrected-simple-v1 added. Usage: python plot_step1_syncal.py"""
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent
R = json.loads((OUT / 'RESULTS_step1_syncal.json').read_text()); L = np.load(OUT / 'LAGS_step1_syncal.npz')
C = {'SynCal': '#6a4ce2', 'TELE': '#257de0', 'PRM-7B': '#f47230', 'PRM-72B': '#00b894'}; GR = '#666666'; TX = '#191919'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c',
                     'axes.labelcolor': TX, 'xtick.color': GR, 'ytick.color': GR})
ks = [0, 1, 2, 3]; T = lambda d: [d[str(k)] if str(k) in d else d[k] for k in ks]
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for n in C:
    r = R[f'{n}|argmax']; y = T(r['hit']); ci = T(r['ci'])
    ax.plot(ks, y, '-o', color=C[n], lw=2, ms=8, label=n + (' (frozen G)' if n == 'SynCal' else ''))
    ax.fill_between(ks, [c[0] for c in ci], [c[1] for c in ci], color=C[n], alpha=.13, lw=0)
    ax.annotate(n, (3.06, y[-1] + (0.012 if n == 'SynCal' else -0.012 if n == 'TELE' else 0)), color=TX, va='center', fontsize=10)
ch = T(R['TELE|argmax']['chance'])
ax.plot(ks, ch, '--', color=GR, lw=2, label='uniform random step'); ax.annotate('random', (3.06, ch[-1]), color=GR, va='center', fontsize=10)
ax.set_xticks(ks); ax.set_xlabel('tolerance k (hit if flag is 0..k steps after the first error)'); ax.set_ylabel('hit rate')
ax.set_ylim(0, 1); ax.set_xlim(-.2, 3.7); ax.grid(axis='y', color='#e6e6e6'); ax.legend(frameon=False, loc='upper left')
ax.set_title('ProcessBench dev, 1,095 wrong answers, argmax readout', color=TX, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'fig1_hit_tolerance.png', dpi=150)
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for n in C:
    for rd, ls in (('argmax', '-'), ('tau_first' if n == 'SynCal' else 'gap', ':')):
        r = R[f'{n}|{rd}']; y = [a - b for a, b in zip(T(r['hit']), T(r['chance']))]
        lab = {'argmax': 'argmax', 'gap': 'GAP first flag', 'tau_first': 'first G > TAU (frozen rule)'}[rd]
        ax.plot(ks, y, ls, marker='o', color=C[n], lw=2, ms=7, label=f'{n} {lab}')
ax.axhline(0, color=GR, lw=1); ax.set_xticks(ks); ax.set_xlabel('tolerance k'); ax.set_ylabel('hit rate minus random')
ax.set_ylim(-.02, .6); ax.grid(axis='y', color='#e6e6e6'); ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper right')
ax.set_title('Gain over random does not grow with tolerance', color=TX, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'fig2_excess_over_random.png', dpi=150)
K, N = L['K'], L['N']
exp = np.zeros(17)
for k, n in zip(K, N):
    for j in range(n): exp[int(np.clip(j - k, -6, 10)) + 6] += 1 / n
exp /= len(K); x = np.arange(17); w = .2
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for off_, n in zip((-1.5 * w, -.5 * w, .5 * w, 1.5 * w), C):
    v = np.bincount(np.clip(L[f'{n}|argmax'] - K, -6, 10) + 6, minlength=17) / len(K)
    ax.bar(x + off_, v, w - .03, color=C[n], label=n)
ax.step(x, exp, where='mid', color=GR, lw=2, ls='--', label='uniform random step')
ax.set_xticks(x); ax.set_xticklabels([('≤-6' if l == -6 else '≥10' if l == 10 else str(l)) for l in range(-6, 11)])
ax.set_xlabel('lag = flagged step minus first-error step (argmax readout)'); ax.set_ylabel('share of wrong answers')
ax.grid(axis='y', color='#e6e6e6'); ax.legend(frameon=False)
ax.set_title('Where the flag lands, ProcessBench dev', color=TX, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'fig3_lag_distribution.png', dpi=150)
