"""DeltaBench official-protocol evaluation + RoPE sanity + step-length diagnostic (CPU). Reads labels."""
import json, csv, ast, sys
import numpy as np
from scipy.stats import spearmanr, rankdata
sys.path.insert(0, '/home/user/work/delta')
import deltabench_official as O, ssl_gap as L
csv.field_size_limit(10**9)
U = '/mnt/user-data/uploads/hd_collection_data/'; SC = U + 'c4u_r1_inputs/crop_ares_all/scores/'
S = np.load(SC + 'SCORES_sa_qwen_prm_deltabench_ext.npz'); u = S['uids'].astype(str); n = S['nonempty_lengths']; off = np.r_[0, np.cumsum(n)]
P7 = np.load(SC + 'SCORES_prm_qwen_prm_deltabench_ext.npz'); P72 = np.load(SC + 'SCORES_prm_qwen_prm_72b_deltabench_ext.npz')
F = np.load(U + 'c4u_r1_inputs/crop_ares_all/full_sa_qwen_prm_deltabench_ext/bank_v3/FEATURES.npz'); names = list(F['names'])
LN = np.load('LEN.npz'); steplen = LN['steplen'].astype(float); ans_tok = LN['ans_tokens']; qtok = LN['q_tokens']
JS = '/home/user/dl/delta/dbench.jsonl'
with open(JS, 'w') as f:
    for r in csv.DictReader(open('/home/user/dl/delta/Deltabench_v1.csv', encoding='utf8')): f.write(json.dumps(r) + '\n')
T = O.official_targets(JS); TE = O.official_targets(JS, error_only=True)
tg = [T[x] for x in u]; tge = [TE[x] for x in u]
Gp = json.load(open('GROUPS_deltabench.json')); grp = np.array([Gp[x] for x in u])
y = np.concatenate([[j + 1 in set(t) for j in range(m)] for t, m in zip(tg, n)])     # union target per section
ye = np.concatenate([[j + 1 in set(t) for j in range(m)] for t, m in zip(tge, n)])
aid = np.repeat(np.arange(len(u)), n); pos = np.concatenate([np.arange(m) for m in n])
start_tok = np.concatenate([np.r_[0, np.cumsum(steplen[a:b])[:-1]] for a, b in zip(off[:-1], off[1:])]) + qtok[aid] + 60
ext_row = (ans_tok + qtok + 60) > 4096; ext_step = ext_row[aid]
s0 = S['score__TELE_N16'].astype(float)
r7 = 1. - P7['score__PRMPROB'].astype(float); r72 = 1. - P72['score__PRMPROB'].astype(float)
assert (P7['uids'].astype(str) == u).all() and (P72['uids'].astype(str) == u).all()
risk = {'MoR_TELE16': s0, 'PRM7B': -r7, 'PRM72B': -r72}        # all risk-high
arms = {'MoR_TELE16_GAP': L.gap_flags(s0, off), 'MoR_TELE16_musigma': O.musigma_flags(s0, True),
        'PRM7B_musigma': O.musigma_flags(r7, False), 'PRM72B_musigma': O.musigma_flags(r72, False),
        'PRM7B_GAP': L.gap_flags(-r7, off), 'PRM72B_GAP': L.gap_flags(-r72, off)}
rng = np.random.default_rng(20261220); ug, inv = np.unique(grp, return_inverse=True); mem = [np.flatnonzero(inv == g) for g in range(len(ug))]
B = [np.concatenate([mem[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(2000)]
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
res = dict(n_answers=len(u), n_sections=int(off[-1]), n_ext_rows=int(ext_row.sum()), arms={}, diffs={}, subsets={})
M = {k: O.per_sample(O.sets_from_flags(v, off), tg) for k, v in arms.items()}
for k, m in M.items():
    sm = O.summarize(m); fl = arms[k]
    res['arms'][k] = dict(f1_macro=sm['f1_macro'], ci=ci([100 * np.nanmean(m['F1'][b]) for b in B]), P=sm['precision_macro'], R=sm['recall_macro'],
                          f1_error_only=O.summarize(O.per_sample(O.sets_from_flags(fl, off), tge))['f1_macro'],
                          flags_per_answer=float(fl.sum() / len(u)), zero_flag_share=float(np.mean(np.add.reduceat(fl.astype(int), off[:-1]) == 0)))
res['target_per_answer'] = float(y.sum() / len(u))
for a, b in [('MoR_TELE16_GAP', 'PRM7B_musigma'), ('MoR_TELE16_GAP', 'PRM72B_musigma'), ('MoR_TELE16_GAP', 'PRM7B_GAP'), ('MoR_TELE16_GAP', 'PRM72B_GAP'), ('MoR_TELE16_musigma', 'PRM7B_musigma')]:
    fa, fb = M[a]['F1'], M[b]['F1']
    res['diffs'][f'{a}-{b}'] = dict(d=100 * float(np.nanmean(fa) - np.nanmean(fb)), ci=ci([100 * (np.nanmean(fa[x]) - np.nanmean(fb[x])) for x in B]))
for k, s in risk.items():
    res.setdefault('hit1', {})[k] = O.hit_at_1(s, True, off, tg)
# within-answer AUC (union target), pooled over answers with both classes
def within_auc(s, yy, mask=None):
    v = []
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        idx = np.arange(a, b) if mask is None else np.arange(a, b)[mask[a:b]]
        yj = yy[idx]
        if yj.sum() == 0 or yj.sum() == len(yj): continue
        r = rankdata(s[idx]); npos = yj.sum(); v.append((r[yj].sum() - npos * (npos + 1) / 2) / (npos * (len(yj) - npos)))
    return float(np.mean(v)), len(v)
res['within_auc'] = {k: within_auc(s, y) for k, s in risk.items()}
# subsets: native vs extended rows; per domain
dom = {}
for r in csv.DictReader(open('/home/user/dl/delta/Deltabench_v1.csv', encoding='utf8')): dom['deltabench:' + r['id']] = r['task_l1']
domv = np.array([dom[x] for x in u])
for name, idx in [('native_rows', np.flatnonzero(~ext_row)), ('extended_rows', np.flatnonzero(ext_row))] + [(f'domain_{d}', np.flatnonzero(domv == d)) for d in np.unique(domv)]:
    res['subsets'][name] = dict(n=int(len(idx)), **{k: float(100 * np.nanmean(M[k]['F1'][idx])) for k in ('MoR_TELE16_GAP', 'PRM7B_musigma', 'PRM72B_musigma', 'PRM7B_GAP', 'PRM72B_GAP')})
for name, msk in [('native_rows', ~ext_step), ('extended_rows', ext_step)]:
    res['subsets'][name]['within_auc'] = {k: within_auc(s, y, msk) for k, s in risk.items()}
# RoPE sanity: raw telemetry by step start-token bucket, native vs extended rows; and AUC before/after 4096 inside extended rows
bins = [0, 1024, 2048, 3072, 4096, 6144, 8192, 12288]; bk = np.digitize(start_tok, bins) - 1
rs = {}
for ch in ('chosen_surprisal', 'q15_H1', 'energy_level', 'top15_turnover'):
    v = F['values'][:, names.index(ch)]
    rs[ch] = {f'{bins[i]}-{bins[i+1]}': dict(native=float(np.median(v[(bk == i) & ~ext_step])) if ((bk == i) & ~ext_step).sum() > 50 else None,
                                              extended=float(np.median(v[(bk == i) & ext_step])) if ((bk == i) & ext_step).sum() > 50 else None,
                                              n_ext=int(((bk == i) & ext_step).sum())) for i in range(len(bins) - 1)}
res['rope_sanity_median_by_position'] = rs
late = start_tok >= 4096
res['rope_auc_in_extended_rows'] = {k: dict(before_4096=within_auc(s, y, ext_step & ~late), after_4096=within_auc(s, y, ext_step & late)) for k, s in risk.items()}
res['error_rate_ext_before_after'] = [float(y[ext_step & ~late].mean()), float(y[ext_step & late].mean())]
# step-length diagnostic
lr = np.concatenate([rankdata(steplen[a:b]) / (b - a) for a, b in zip(off[:-1], off[1:])])
diag = {}
for k, s in risk.items():
    z = L.answer_z(s, off)
    diag[k] = dict(spearman_global=float(spearmanr(s, steplen)[0]), spearman_within_answer=float(np.nanmean([spearmanr(s[a:b], steplen[a:b])[0] for a, b in zip(off[:-1], off[1:]) if b - a > 3])))
q = np.quantile(steplen, [0, .2, .4, .6, .8, 1]); qb = np.clip(np.digitize(steplen, q[1:-1]), 0, 4)
diag['length_quintile_edges_tokens'] = q.tolist()
diag['error_rate_by_len_quintile'] = [float(y[qb == i].mean()) for i in range(5)]
for k in ('MoR_TELE16_GAP', 'PRM7B_musigma', 'PRM72B_musigma'):
    fl = arms[k]; diag[f'flag_rate_by_len_quintile_{k}'] = [float(fl[qb == i].mean()) for i in range(5)]
    diag[f'precision_by_len_quintile_{k}'] = [float(y[(qb == i) & fl].mean()) if ((qb == i) & fl).sum() else None for i in range(5)]
# within-answer length AUC: how well length alone predicts error (longer = risk)
diag['within_auc_length_only'] = within_auc(steplen, y); diag['within_auc_position_only'] = within_auc(pos.astype(float), y)
for k, s in risk.items(): diag[f'within_auc_{k}_by_len_quintile'] = [within_auc(s, y, qb == i)[0] for i in range(5)]
res['length_diag'] = diag
json.dump(res, open('EVAL_DELTABENCH.json', 'w'), indent=1, default=float)
np.savez('PLOTDATA.npz', steplen=steplen, y=y, s0=s0, r7=r7, r72=r72, qb=qb, start_tok=start_tok, ext_step=ext_step, gap=arms['MoR_TELE16_GAP'], p7=arms['PRM7B_musigma'], p72=arms['PRM72B_musigma'], off=off)
print(json.dumps(res, indent=1, default=float))
