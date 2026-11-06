"""Charts for stage 3.  python plot.py -> 01_lag_profiles.png, 02_lambda.png, 03_arms.png, 04_reliability.png"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
CELLS = list(R)
SHORT = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
COL = {'C10': '#2b6cb0', 'C13': '#c05621', 'label': '#222222'}


def title(k):
    b, p, _ = k.split('|'); return f"{'PRMBench' if b == 'prmbench' else 'Socratic'} {SHORT[p]}"


L = [1, 2, 3, 4]
fig, ax = plt.subplots(2, 4, figsize=(17, 7.5), sharey=True)
for a, k in zip(ax.flat, CELLS):
    lab = R[k]['_label']['lag_corr']; a.plot(L, [lab[str(l)] for l in L], 'k-o', lw=2, label='true labels (labelled)')
    for cn in ('C10', 'C13'):
        dv = R[k][cn]['_diag']['votes']
        a.plot(L, [dv['all']['rho'][str(l)] for l in L], '-o', color=COL[cn], label=f'{cn} votes, plain')
        a.plot(L, [dv['all']['rho'][str(l)] - dv['all']['perm'][str(l)] for l in L], '--s', color=COL[cn], label=f'{cn} votes, minus permutation null')
    dx = R[k]['C10']['_diag']['scores']
    a.plot(L, [dx['all']['rho'][str(l)] for l in L], ':^', color='#2f855a', label='C10 group scores, plain')
    a.axhline(0, color='grey', lw=.6); a.set_title(title(k)); a.set_xticks(L); a.set_xlabel('lag')
ax[0, 0].set_ylabel('projection on the cross-group factor'); ax[1, 0].set_ylabel('projection on the cross-group factor')
ax[0, 0].legend(fontsize=7, loc='upper right')
fig.suptitle('Lag profile within answers: votes carry more lag-1 dependence than the labels, and decay faster than geometric')
fig.tight_layout(); fig.savefig(HERE / '01_lag_profiles.png', dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
x = np.arange(len(CELLS)); wdt = .13
for a, (key, lab) in zip(ax, (('lam', 'lambda = a - b'), ('a', 'a = P(err | previous err)'))):
    tv = [R[k]['_label']['a'] - R[k]['_label']['b'] if key == 'lam' else R[k]['_label']['a'] for k in CELLS]
    a.scatter(x, tv, color='k', marker='*', s=160, zorder=5, label='true (labelled)')
    j = 0
    for cn in ('C10', 'C13'):
        d = [R[k][cn]['_diag'] for k in CELLS]
        for nm, get, mk in (('plain', lambda z: z['chains']['plain'], 'o'), ('corrected', lambda z: z['chains']['corr'], 's'),
                            ('EM', lambda z: dict(lam=z['EM']['a'] - z['EM']['b'], a=z['EM']['a']), '^')):
            a.scatter(x + (j - 2.5) * wdt, [get(z)[key] for z in d], color=COL[cn], marker=mk, label=f'{cn} {nm}', alpha=.85)
            j += 1
    a.set_xticks(x); a.set_xticklabels([title(k) for k in CELLS], rotation=30, ha='right', fontsize=8); a.set_title(lab); a.grid(alpha=.3)
ax[0].legend(fontsize=7, ncol=2)
fig.suptitle('Label-free transition estimates against the label-derived truth')
fig.tight_layout(); fig.savefig(HERE / '02_lambda.png', dpi=130); plt.close(fig)

ARMS = ['corr.t1.COUNT', 'corr.tsoft.COUNT', 'plain.t1.COUNT', 'EM.COUNT', 'corr.t1.RANK', 'corr.tsoft.RANK', 'plain.t1.RANK', 'EM.RANK', 'label_POSITION']
fig, ax = plt.subplots(2, 1, figsize=(17, 8.5), sharex=True)
for a, cn in zip(ax, ('C10', 'C13')):
    for i, arm in enumerate(ARMS):
        for jk, k in enumerate(CELLS):
            o = R[k][cn][f'{cn}.{arm}']['minus_carry']['official']; xx = jk + (i - 4) * .09
            a.errorbar(xx, o['delta'], yerr=[[o['delta'] - o['ci'][0]], [o['ci'][1] - o['delta']]], fmt='o', ms=4,
                       color=plt.cm.tab10(i), label=arm if jk == 0 else None, capsize=2)
    a.axhline(0, color='k', lw=.7); a.set_ylabel(f'PRMScore minus {cn}'); a.set_ylim(-8, 5); a.grid(alpha=.3)
    a.set_title(f'{cn}: HMM arms against the carry (95% paired bootstrap); position control clipped at -8')
ax[0].legend(fontsize=7, ncol=5, loc='lower left')
ax[1].set_xticks(range(len(CELLS))); ax[1].set_xticklabels([title(k) for k in CELLS], rotation=20, ha='right')
fig.tight_layout(); fig.savefig(HERE / '03_arms.png', dpi=130); plt.close(fig)

fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
for a, k in zip(ax.flat, CELLS):
    for cn in ('C10', 'C13'):
        for src, ls in (('carry', '-'), ('hmm', '--')):
            rel = R[k][cn]['_diag']['label_reliability_carry'] if src == 'carry' else R[k][cn][f'{cn}.corr.t1.RANK']['label_reliability']
            b = [r for r in rel['bins'] if r['n'] >= 30]
            a.plot([r['mean_p'] for r in b], [r['err_rate'] for r in b], ls + 'o', ms=3, color=COL[cn],
                   label=f"{cn} {'posterior' if src == 'carry' else 'HMM q'} (ECE {rel['ece']:.3f})")
    a.plot([0, 1], [0, 1], color='grey', lw=.7); a.set_title(title(k)); a.legend(fontsize=6.5); a.set_xlabel('predicted P(error)')
ax[0, 0].set_ylabel('observed error rate'); ax[1, 0].set_ylabel('observed error rate')
fig.suptitle('Reliability (labelled diagnostic): bins with >= 30 steps')
fig.tight_layout(); fig.savefig(HERE / '04_reliability.png', dpi=130); plt.close(fig)
print('ok')
