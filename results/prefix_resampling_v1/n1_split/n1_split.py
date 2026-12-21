"""Descriptive (post NO-GO; coordinator request 2026-12-21, N5 + K/U/M). PB dev only; PB test not touched.
  python n1_split.py <hd_collection_data root> <stage2 SUMMARY.json> <OUT dir>
(1) First-error AUC per telemetry family, stratified by reader success q(0) bins {0, (0,.5), >=.5}.
    Families (one representative each, declared here; the feature-families thread definitions were not available):
      level    = N1 L_j (top10 mean token entropy, H = cs - ex)       [TOK_processbench_C]
      surprise = N1 Z_j (realized_z core)                             [TOK_processbench_C]
      change   = step5 'realized_drv'                                  [STEPS_processbench_C]
      digits   = step5 'digit_alternative'                             [STEPS_processbench_C] (descriptive only; digits excluded from methods)
      G        = frozen SynCal-corrected-simple-v1 score (reference)
    All raw (not detrended), higher = more suspicious. Pooled AUC: positives = first-error steps of wrong answers in the bin;
    negatives = steps before the first error in those answers + all steps of clean answers in the same bin.
    Within-answer AUC: per wrong answer with >=1 earlier step, share of earlier steps scored below the error step (ties 1/2), averaged.
(2) hit@1 of R0 and R1-SML split by the N1 class (q=.75 primary; K, KU, U, S, M-strict) of the first-error step.
    Class computed with n1_kus.step_stats + the same detrend/threshold code; reproduction checked against RESULTS_N1.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

UP = Path(sys.argv[1]); SUMM = sys.argv[2]; OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent; N1D = HERE.parent / 'n1_from_theory'
sys.argv = [sys.argv[0], str(UP), str(OUT / '_n1tmp')]
sys.path.insert(0, str(N1D)); import n1_kus as N1
sys.path.insert(0, str(HERE.parent / 'stage2')); import stage2 as S2
CAP = 9

# ---- N1 classes, PB dev (mirror n1_kus.run, q = .75) ----
uids, so, Z, Lv, ntok = N1.step_stats('processbench')
sp = N1.SPLIT['processbench']; dev = np.array([sp[u][1] == 'dev' for u in uids])
ns = np.diff(so); fe = N1.labels('processbench', uids, ns)
ans = np.repeat(np.arange(len(uids)), ns); idx = np.concatenate([np.arange(n) for n in ns])
Zr, Lr = Z.copy(), Lv.copy()
keep = dev[ans] & np.isfinite(Z) & np.isfinite(Lv); pos = np.minimum(idx, CAP)
for X in (Z, Lv):
    med = {p: np.median(X[keep & (pos == p)]) for p in range(CAP + 1)}
    X[keep] -= np.array([med[p] for p in pos[keep]])
zq, lq = np.quantile(Z[keep], .75), np.quantile(Lv[keep], .75)
l25, zmed = np.quantile(Lv[keep], .25), np.quantile(Z[keep], .5)
fe_a = np.array(fe)[ans]; is_err = keep & (fe_a >= 0) & (idx == fe_a)
cls = np.full(len(Z), 'NA', dtype=object)
hz, hl = Z >= zq, Lv >= lq
cls[keep & hz & ~hl] = 'K'; cls[keep & hz & hl] = 'KU'; cls[keep & ~hz & hl] = 'U'; cls[keep & ~hz & ~hl] = 'S'
ref = json.load(open(N1D / 'RESULTS_N1.json'))['0.75']['shares']['processbench']
E = np.flatnonzero(is_err)
repro = {k: dict(mine=float(np.mean(cls[E] == k)), n1=ref[k]['err']) for k in ('K', 'KU', 'U', 'S')}
repro['thr'] = dict(mine=[float(zq), float(lq)], n1=[json.load(open(N1D / 'RESULTS_N1.json'))['0.75']['thresholds']['processbench'][x] for x in 'zl'])
assert all(abs(v['mine'] - v['n1']) < 1e-9 for k, v in repro.items() if k != 'thr'), repro
mstrict = keep & ~hz & ~hl & (Lv < l25) & (Z < zmed)
fe_cls = {}
for i in E:
    u = uids[ans[i]]; fe_cls[u] = dict(cls=cls[i], mstrict=bool(mstrict[i]))

# ---- stage-2 per-answer data (label-free part) + flags ----
summ = json.load(open(SUMM))
rows = {json.loads(l)['uid']: json.loads(l) for l in open(S2.HERE.parent / 'stage0/gen_input_pbdev.jsonl', encoding='utf-8')}
per = S2.label_free(summ, rows, np.load(S2.HERE.parent / 'stage0/G_syncal_pbdev.npz'))
S2.fit_sml(per); S2.fit_sml(per, anchor=True, key='sml_anchor'); S2.fit_sml(per, key='sml_td', jkey='Jd')
fl = S2.flags(per)
gold = {g['uid']: g for g in json.load(open(S2.GOLD))}
FE = {u: next((k for k in range(d['m']) if gold[u]['include'][k] and not gold[u]['correct'][k]), -1) for u, d in per.items()}
wrong = [u for u in per if FE[u] >= 0]
assert set(wrong) == set(fe_cls) | (set(wrong) - set(fe_cls)) and len(set(wrong) & set(fe_cls)) == len(fe_cls) == len(wrong), (len(wrong), len(fe_cls))
for u in wrong:
    assert FE[u] == fe[list(uids).index(u)]

# (2) hit@1 by class
item2 = {}
for k in ('K', 'KU', 'U', 'S', 'Mstrict', 'all'):
    us = [u for u in wrong if k == 'all' or (fe_cls[u]['mstrict'] if k == 'Mstrict' else fe_cls[u]['cls'] == k)]
    item2[k] = dict(n=len(us), **{R: float(np.mean([fl[u][R] == FE[u] for u in us])) for R in ('R0', 'R1_SML', 'R1')},
                    in_candidates=float(np.mean([FE[u] in [x['c'] for x in per[u]['items']] for u in us])),
                    maxJ_mean=float(np.nanmean([fl[u]['maxJ'] for u in us])),
                    q0_mean=float(np.mean([per[u]['q'][0] for u in us])))

# (1) family AUC by q(0) bin
ST = np.load(UP / 'ssl_one_experiment_v1/steps/STEPS_processbench_C.npz', allow_pickle=True)
assert (ST['uids'].astype(str) == uids).all() and (ST['offsets'] == so).all()
sn = list(ST['step_names'])
fam = {'level': Lr, 'surprise': Zr, 'change': ST['step5'][:, sn.index('realized_drv')].astype(float),
       'digits': ST['step5'][:, sn.index('digit_alternative')].astype(float)}
Gz = np.load(S2.HERE.parent / 'stage0/G_syncal_pbdev.npz'); gu = list(Gz['uids'].astype(str))
uix = {u: i for i, u in enumerate(uids)}

def series(u, f):
    i = uix[u]; a, b = so[i], so[i + 1]
    if f == 'G':
        j = gu.index(u); return np.asarray(Gz['G'][Gz['off'][j]:Gz['off'][j + 1]], float)
    return fam[f][a:b]

def binof(q0):
    return 'q0=0' if q0 == 0 else ('0<q0<.5' if q0 < .5 else 'q0>=.5')

def auc(p, n):
    p, n = np.asarray(p), np.asarray(n)
    if len(p) == 0 or len(n) == 0: return float('nan')
    r = rankdata(np.r_[p, n]); return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))

item1 = {}
for b in ('q0=0', '0<q0<.5', 'q0>=.5', 'all'):
    ub = [u for u in per if b == 'all' or binof(per[u]['q'][0]) == b]
    wb = [u for u in ub if FE[u] >= 0]
    item1[b] = dict(n_wrong=len(wb), n_clean=len(ub) - len(wb))
    for f in ('level', 'surprise', 'change', 'digits', 'G'):
        P, N, wa = [], [], []
        for u in ub:
            s = series(u, f); m = np.isfinite(s)
            if FE[u] >= 0:
                e = FE[u]
                if not m[e]: continue
                P.append(s[e]); pre = s[:e][m[:e]]; N += list(pre)
                if len(pre): wa.append(float(np.mean((pre < s[e]) + .5 * (pre == s[e]))))
            else:
                N += list(s[m])
        item1[b][f] = dict(pooled_auc=auc(P, N), within_auc=float(np.mean(wa)) if wa else float('nan'), n_within=len(wa))
res = dict(reproduction_check=repro, item1_family_auc_by_q0=item1, item2_hit1_by_N1_class=item2)
json.dump(res, open(OUT / 'N1_SPLIT.json', 'w'), indent=1)
print(json.dumps(repro)); 
for b, v in item1.items():
    print(b, v['n_wrong'], v['n_clean'], {f: (round(v[f]['pooled_auc'], 3), round(v[f]['within_auc'], 3)) for f in ('level', 'surprise', 'change', 'digits', 'G')})
for k, v in item2.items():
    print(k, {a: (round(x, 3) if isinstance(x, float) else x) for a, x in v.items()})
