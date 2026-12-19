"""Figures for step 1 (lag analysis). Usage: python plot_step1.py <hd_collection_data dir>"""
import sys, json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], sys.argv[1]]
exec(open(OUT / 'anchor_origin.py').read().split("if __name__")[0])
R = json.loads((OUT / 'RESULTS_step1.json').read_text()); L = np.load(OUT / 'LAGS_step1.npz')
C = {'TELE': '#257de0', 'PRM-7B': '#f47230', 'PRM-72B': '#00b894'}; GR = '#666666'; TX = '#191919'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c',
                     'axes.labelcolor': TX, 'xtick.color': GR, 'ytick.color': GR})
ks = [0, 1, 2, 3]
# fig1: hit@1 with tolerance
fig, ax = plt.subplots(figsize=(7, 4.6))
for n in C:
    y = [R[f'{n}|dev']['argmax']['hit'][f'tol{k}'] for k in ks]
    lo = [R[f'{n}|dev']['argmax']['ci'][f'tol{k}'][0] for k in ks]; hi = [R[f'{n}|dev']['argmax']['ci'][f'tol{k}'][1] for k in ks]
    ax.plot(ks, y, '-o', color=C[n], lw=2, ms=8, label=n); ax.fill_between(ks, lo, hi, color=C[n], alpha=.15, lw=0)
    ax.annotate(n, (3.05, y[-1]), color=TX, va='center', fontsize=10)
ch = [R['TELE|dev']['argmax']['chance'][f'tol{k}'] for k in ks]
ax.plot(ks, ch, '--', color=GR, lw=2, label='uniform random step'); ax.annotate('random', (3.05, ch[-1]), color=GR, va='center', fontsize=10)
ax.set_xticks(ks); ax.set_xlabel('tolerance k (hit if flag is 0..k steps after the first error)'); ax.set_ylabel('hit rate')
ax.set_ylim(0, 1); ax.set_xlim(-.2, 3.6); ax.grid(axis='y', color='#e6e6e6'); ax.legend(frameon=False, loc='upper left')
ax.set_title('ProcessBench dev, 1,095 wrong answers, argmax readout', color=TX, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'fig1_hit_tolerance.png', dpi=150)
# fig2: excess over random
fig, ax = plt.subplots(figsize=(7, 4.2))
for n in C:
    for rd, ls in (('argmax', '-'), ('gap', ':')):
        y = [R[f'{n}|dev'][rd]['hit'][f'tol{k}'] - R[f'{n}|dev'][rd]['chance'][f'tol{k}'] for k in ks]
        ax.plot(ks, y, ls, marker='o', color=C[n], lw=2, ms=8, label=f'{n} {"argmax" if rd=="argmax" else "GAP first flag"}')
ax.axhline(0, color=GR, lw=1); ax.set_xticks(ks); ax.set_xlabel('tolerance k'); ax.set_ylabel('hit rate minus random')
ax.set_ylim(0, .55); ax.grid(axis='y', color='#e6e6e6'); ax.legend(frameon=False, fontsize=9, ncol=2, loc='upper right')
ax.set_title('Gain over random does not grow with tolerance', color=TX, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'fig2_excess_over_random.png', dpi=150)
# fig3: lag distribution TELE argmax vs uniform-random expectation
D = load(); wrong = [i for i, c in enumerate(D['corr']) if (~c).any() and D['side'][i] == 'dev']
exp = np.zeros(17)
for i in wrong:
    n = len(D['corr'][i]); k = int(np.argmax(~D['corr'][i]))
    for j in range(n): exp[int(np.clip(j - k, -6, 10)) + 6] += 1 / n
exp /= len(wrong)
lags = np.arange(-6, 11); x = np.arange(17)
fig, ax = plt.subplots(figsize=(8, 4.4))
w = .27
for off_, n in zip((-w, 0, w), C):
    v = np.bincount(np.clip(L[f'{n}|dev|argmax'], -6, 10) + 6, minlength=17) / len(wrong)
    ax.bar(x + off_, v, w - .03, color=C[n], label=n)
ax.step(x, exp, where='mid', color=GR, lw=2, ls='--', label='uniform random step')
ax.set_xticks(x); ax.set_xticklabels([('≤-6' if l == -6 else '≥10' if l == 10 else str(l)) for l in lags])
ax.set_xlabel('lag = flagged step minus first-error step (argmax readout)'); ax.set_ylabel('share of wrong answers')
ax.grid(axis='y', color='#e6e6e6'); ax.legend(frameon=False)
ax.set_title('Where the flag lands, ProcessBench dev', color=TX, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'fig3_lag_distribution.png', dpi=150)
np.save(OUT / 'uniform_lag_expectation.npy', exp)
print('uniform exp', np.round(exp, 3))
