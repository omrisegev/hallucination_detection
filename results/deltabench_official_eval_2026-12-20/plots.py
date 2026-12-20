import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = '/mnt/project-files/deltabench_eval_2026-12-20/'
r = json.load(open('EVAL_DELTABENCH.json')); x = json.load(open('EXTRA_DIAG.json'))
BL, OR, AQ, GR, TX, T2 = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#191919', '#666666'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TX, 'xtick.color': T2, 'ytick.color': T2})
rows = [('Ours: TELE16 L-SML + GAP (no PRM)', r['arms']['MoR_TELE16_GAP'], BL),
        ('PRM-72B, official mu-sigma', r['arms']['PRM72B_musigma'], OR), ('PRM-7B, official mu-sigma', r['arms']['PRM7B_musigma'], OR),
        ('PRM-72B + GAP (our count rule)', r['arms']['PRM72B_GAP'], AQ), ('PRM-7B + GAP (our count rule)', r['arms']['PRM7B_GAP'], AQ),
        ('Ours s0, official mu-sigma', r['arms']['MoR_TELE16_musigma'], BL),
        ('Reference: step length only + GAP', dict(f1_macro=x['ref_length_only_GAP'], ci=None), GR),
        ('Reference: random steps, same count', dict(f1_macro=x['ref_random_same_k_GAP_mean20'], ci=None), GR)]
fig, ax = plt.subplots(figsize=(8, 4.2)); yy = np.arange(len(rows))[::-1]
for yv, (lab, a, c) in zip(yy, rows):
    ax.barh(yv, a['f1_macro'], color=c, height=.55, alpha=.55 if 'mu-sigma' in lab and 'Ours' in lab else 1)
    if a['ci']: ax.errorbar(a['f1_macro'], yv, xerr=[[a['f1_macro'] - a['ci'][0]], [a['ci'][1] - a['f1_macro']]], color=TX, lw=1, capsize=3)
    ax.text((a['ci'][1] if a['ci'] else a['f1_macro']) + .6, yv, f"{a['f1_macro']:.1f}", va='center', color=TX)
ax.set_yticks(yy); ax.set_yticklabels([r_[0] for r_ in rows]); ax.set_xlabel('DeltaBench official section macro-F1 (x100), 1,236 answers'); ax.set_xlim(0, 40)
ax.set_title('DeltaBench, official protocol (95% CI, question-group bootstrap)', loc='left', color=TX, fontsize=11)
fig.tight_layout(); fig.savefig(OUT + 'fig1_deltabench_f1.png', dpi=150)
d = r['length_diag']; q = d['length_quintile_edges_tokens']; labs = [f'Q{i+1}\n{int(q[i])}-{int(q[i+1])}' for i in range(5)]
fig, axs = plt.subplots(1, 2, figsize=(10, 4)); xi = np.arange(5)
ax = axs[0]
ax.plot(xi, 100 * np.array(d['error_rate_by_len_quintile']), color=TX, lw=2, marker='o', ms=8, label='True error rate')
ax.plot(xi, 100 * np.array(d['flag_rate_by_len_quintile_MoR_TELE16_GAP']), color=BL, lw=2, marker='o', ms=8, label='Flag rate, ours (TELE16+GAP)')
ax.plot(xi, 100 * np.array(d['flag_rate_by_len_quintile_PRM7B_musigma']), color=OR, lw=2, marker='o', ms=8, label='Flag rate, PRM-7B mu-sigma')
ax.plot(xi, 100 * np.array(d['flag_rate_by_len_quintile_PRM72B_musigma']), color=AQ, lw=2, marker='o', ms=8, label='Flag rate, PRM-72B mu-sigma')
ax.set_xticks(xi); ax.set_xticklabels(labs); ax.set_xlabel('Step length quintile (tokens)'); ax.set_ylabel('% of steps'); ax.legend(frameon=False, fontsize=9)
ax.set_title('Who gets flagged, by step length', loc='left', color=TX)
ax = axs[1]
for k, c, lab in (('MoR_TELE16', BL, 'Ours (TELE16 score)'), ('PRM7B', OR, 'PRM-7B'), ('PRM72B', AQ, 'PRM-72B')):
    ax.plot(xi, d[f'within_auc_{k}_by_len_quintile'], color=c, lw=2, marker='o', ms=8, label=lab)
ax.axhline(.5, color=GR, lw=1, ls='--'); ax.set_xticks(xi); ax.set_xticklabels(labs); ax.set_xlabel('Step length quintile (tokens)')
ax.set_ylabel('Within-answer AUC (steps of similar length)'); ax.legend(frameon=False, fontsize=9); ax.set_title('Ranking among steps of similar length', loc='left', color=TX)
fig.tight_layout(); fig.savefig(OUT + 'fig2_step_length.png', dpi=150)
