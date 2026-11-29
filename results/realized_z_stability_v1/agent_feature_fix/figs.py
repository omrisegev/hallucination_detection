from common import *
import transforms as T
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C1, C2, C3, GR = '#257de0', '#f47230', '#00b894', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GR, 'axes.grid': True, 'grid.color': '#e6e6e6'})
D = load_all(); F = json.load(open(HERE / 'FINAL_EVAL.json'))
# Fig 1: clean-step answer-z by position, before / after position centering (dev)
fig, ax = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True)
for i, bench in enumerate(('processbench', 'prmbench')):
    P, e = D[bench, 'C', 'dev']; fw = first_wrong(P); a = answer_index(P); B = T.base(P)
    clean = (fw[a] < 0) | (P.pos < fw[a]); err = (fw[a] >= 0) & (P.pos == fw[a]); js = np.arange(8)
    for k, f in enumerate(('cs', 'rz', 'rd')):
        z0 = T.az(B[f], P.off); z1 = L.answer_z_masked(T.pos_center(B[f], P), P.off, np.ones(len(z0), bool))
        A = ax[i, k]
        for z, col, lab in ((z0, C1, 'base'), (z1, C2, 'position-centered')):
            A.plot(js, [z[clean & (P.pos == j)].mean() for j in js], '-o', color=col, lw=2, ms=4, label=f'{lab}, correct steps')
            A.plot(js, [z[err & (P.pos == j)].mean() for j in js], '--', color=col, lw=1.5, label=f'{lab}, first error')
        A.set_title(f"{'PB' if bench == 'processbench' else 'PRMBench'} dev: {dict(cs='chosen_surprisal', rz='realized_z', rd='realized_drv')[f]}")
        A.axhline(0, color=GR, lw=.8)
        if i == 1: A.set_xlabel('step index')
        if k == 0: A.set_ylabel('mean answer-z')
ax[0, 0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(HERE / 'fig1_position_profile.png', dpi=130)
# Fig 2: fused deltas with 95% CI
names = ['T1_poscenter_3', 'T1b_poscenter_3_devtable', 'T2_poscenter_cs_rd', 'T3_poscenter_3_early', 'T4_rz_avg_reconstruction', 'T5_poscenter_13ch']
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for k, bench in enumerate(('processbench', 'prmbench')):
    A = ax[k]
    for side, col, off in (('dev', C1, -.15), ('test', C2, .15)):
        c = F[f'{bench}/{side}']
        for i, n in enumerate(names):
            if n not in c: continue
            r = c[n]; A.errorbar(r['delta'], i + off, xerr=[[r['delta'] - r['ci'][0]], [r['ci'][1] - r['delta']]], fmt='o', color=col, ms=5, lw=2, capsize=0, label=side if i == 0 else None)
    A.axvline(0, color=GR, lw=1); A.set_yticks(range(len(names))); A.set_yticklabels(names); A.invert_yaxis()
    A.set_xlabel('delta vs Top10 method of record, ' + ('PB macro SLA (pts)' if bench == 'processbench' else 'PRMScore (pts)'))
    A.set_title('ProcessBench' if bench == 'processbench' else 'PRMBench'); A.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(HERE / 'fig2_fused_deltas.png', dpi=130)
# Fig 3: per-feature metric (a, R0 scale) and (b), base vs T1, test side
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
lab = []; x = 0
for k, met in enumerate(('a_R0', 'b')):
    A = ax[k]; xt = []
    for bench in ('processbench', 'prmbench'):
        for f in ('cs', 'rz', 'rd'):
            b0 = F[f'{bench}/test']['base']['feat'][f][met]; b1 = F[f'{bench}/test']['T1_poscenter_3']['feat'][f][met]
            i = len(xt); A.bar(i - .2, b0 - .5, .38, bottom=.5, color=C1, label='base' if i == 0 else None)
            A.bar(i + .2, b1 - .5, .38, bottom=.5, color=C2, label='T1 position-centered' if i == 0 else None)
            xt.append(f"{'PB' if bench == 'processbench' else 'PRMB'}\n{dict(cs='surpr', rz='real_z', rd='real_drv')[f]}")
    A.set_xticks(range(len(xt))); A.set_xticklabels(xt); A.set_ylim(.5, .85)
    A.set_title({'a_R0': '(a) position x length stratified AUC, fusion-input scale, test', 'b': '(b) within-answer AUC, first error vs all steps, test'}[met], fontsize=9)
    A.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(HERE / 'fig3_feature_auc.png', dpi=130)
