"""Score frozen SynCal-corrected-simple-v1 (V3-only deviation) on DeltaBench, official protocol. Reads labels.
python eval_syncal.py EVERY_WRONG.npz (Deltabench_v1.csv | DELTABENCH_TARGETS.jsonl) SCORES_DIR OUT_JSON   (run from this folder)"""
import json, csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import deltabench_official as O, ssl_gap as L
csv.field_size_limit(10**9)
ew, csvp, scd, outp = sys.argv[1:5]; scd = Path(scd)
S = np.load(scd / 'SCORES_sa_qwen_prm_deltabench_ext.npz'); u = S['uids'].astype(str); n = S['nonempty_lengths']; off = np.r_[0, np.cumsum(n)]
E = np.load(ew); eu = E['uids'].astype(str); eoff = E['off']
pos = {x: j for j, x in enumerate(eu)}; assert set(eu) == set(u)
idx = np.concatenate([np.arange(eoff[pos[x]], eoff[pos[x] + 1]) for x in u]); assert len(idx) == off[-1]
assert (np.diff(eoff)[[pos[x] for x in u]] == n).all()
sflag = E['flags'][idx].astype(bool); G = E['score'][idx].astype(float); sgap = E['gap'][idx].astype(bool)
if csvp.endswith('.jsonl'):
    js = csvp                       # DELTABENCH_TARGETS.jsonl: id + the two label columns of Deltabench_v1.csv
else:
    js = HERE / '_dbench.jsonl'
    with open(js, 'w') as f:
        for r in csv.DictReader(open(csvp, encoding='utf8')): f.write(json.dumps(r) + '\n')
T = O.official_targets(js); TE = O.official_targets(js, error_only=True); tg = [T[x] for x in u]; tge = [TE[x] for x in u]
y = np.concatenate([[j + 1 in set(t) for j in range(m)] for t, m in zip(tg, n)])
P7 = np.load(scd / 'SCORES_prm_qwen_prm_deltabench_ext.npz'); P72 = np.load(scd / 'SCORES_prm_qwen_prm_72b_deltabench_ext.npz')
r7 = 1 - P7['score__PRMPROB'].astype(float); r72 = 1 - P72['score__PRMPROB'].astype(float); s0 = S['score__TELE_N16'].astype(float)
arms = {'SynCal_simple_V3only': sflag, 'SynCal_G_GAP_only': sgap, 'SynCal_G_musigma': O.musigma_flags(G, True),
        'MoR_TELE16_GAP': L.gap_flags(s0, off), 'PRM7B_musigma': O.musigma_flags(r7, False), 'PRM72B_musigma': O.musigma_flags(r72, False)}
Gp = json.load(open(HERE / 'GROUPS_deltabench.json')); grp = np.array([Gp[x] for x in u])
rng = np.random.default_rng(20261220); ug, inv = np.unique(grp, return_inverse=True); mem = [np.flatnonzero(inv == g) for g in range(len(ug))]
B = [np.concatenate([mem[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(2000)]
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
M = {k: O.per_sample(O.sets_from_flags(v, off), tg) for k, v in arms.items()}
res = dict(n_answers=len(u), n_steps=int(off[-1]), arms={}, diffs={})
for k, m in M.items():
    sm = O.summarize(m); fl = arms[k]
    res['arms'][k] = dict(f1_macro=sm['f1_macro'], ci=ci([100 * np.nanmean(m['F1'][b]) for b in B]), P=sm['precision_macro'], R=sm['recall_macro'],
                          f1_error_only=O.summarize(O.per_sample(O.sets_from_flags(fl, off), tge))['f1_macro'], flags_per_answer=float(fl.sum() / len(u)),
                          zero_flag_share=float(np.mean(np.add.reduceat(fl.astype(int), off[:-1]) == 0)), step_precision=float(y[fl].mean()) if fl.any() else None)
for a in ('MoR_TELE16_GAP', 'PRM7B_musigma', 'PRM72B_musigma'):
    fa, fb = M['SynCal_simple_V3only']['F1'], M[a]['F1']
    res['diffs'][f'SynCal_simple-{a}'] = dict(d=100 * float(np.nanmean(fa) - np.nanmean(fb)), ci=ci([100 * (np.nanmean(fa[x]) - np.nanmean(fb[x])) for x in B]))
def wauc(s):
    v = []
    for a, b in zip(off[:-1], off[1:]):
        yj = y[a:b]
        if 0 < yj.sum() < len(yj):
            r = rankdata(s[a:b]); p = yj.sum(); v.append((r[yj].sum() - p * (p + 1) / 2) / (p * (len(yj) - p)))
    return float(np.mean(v))
LN = np.load(HERE / 'LEN.npz'); assert (LN['uids'].astype(str) == u).all(); sl = LN['steplen'].astype(float)
res['G_within_auc'] = wauc(G); res['G_hit1'] = O.hit_at_1(G, True, off, tg)
res['G_within_spearman_len'] = float(np.nanmean([spearmanr(G[a:b], sl[a:b])[0] for a, b in zip(off[:-1], off[1:]) if b - a > 3]))
res['G_corr_s0_pearson'] = float(np.corrcoef(G, s0)[0, 1])
json.dump(res, open(outp, 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
