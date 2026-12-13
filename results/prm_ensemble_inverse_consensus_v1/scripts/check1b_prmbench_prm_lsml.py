"""Check 1b (optional, 2026-12-14): the same L-SML over 4 PRMs on PRMBench (full step labels).
Scores: PC hd_collection_data/prmbench/ABL5_SCORES_<prm>.npz (prm_boost_collection_v1 export, 6,969 rows).
Views: logit(1 - reward) per PRM, z-scored over all steps. Labels: prmbench_meta.json (1-based error_steps).
Rules: native (PRM reward < .5 -> error; ensembles: flag-rate quota = mean native flag rate of the 4 PRMs) and
Q80 (within-answer z-score, global 80th percentile, as in the 2026-10-18 voters run).
PRMScore = official port (spectral_utils/prmbench.py snapshot, validity fallback for redundency/circular).
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / 'lib'))
import fusion_utils_snapshot as FU  # noqa: E402
import prmbench_eval_snapshot as PE  # noqa: E402

S = Path('/mnt/user-data/uploads/hd_collection_data/prmbench')
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
NAMES = {'qwen_prm_7b': 'Qwen-PRM-7B', 'qwen_prm_72b': 'Qwen-PRM-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
meta = json.loads((W / 'data/prmbench_meta.json').read_text())['rows']
Z = {p: np.load(S / f'ABL5_SCORES_{p}.npz') for p in PRMS}
rid = Z[PRMS[0]]['row_ids']; off = Z[PRMS[0]]['offsets']
for p in PRMS: assert np.array_equal(Z[p]['row_ids'], rid) and np.array_equal(Z[p]['offsets'], off)
M = {m['idx']: m for m in meta}
cls_of = {m['idx']: m['classification'] for m in meta}
idx = []
for r in rid:
    hit = [k for k in (r.split('_', 1)[1], r) if k in M]
    if not hit:  # classification names can contain '_'
        hit = [r[len(c) + 1:] for c in set(cls_of.values()) if r.startswith(c + '_') and r[len(c) + 1:] in M]
    idx.append(hit[0])
idx = np.array(idx); n_ans = len(idx); n_st = int(off[-1])
y = np.zeros(n_st, int)
for i, k in enumerate(idx):
    for s in M[k]['error_steps']:
        if 1 <= s <= off[i + 1] - off[i]: y[off[i] + s - 1] = 1
ctrl = np.array([M[k]['classification'] == 'correct' for k in idx])
ans_y = np.array([y[a:b].any() for a, b in zip(off[:-1], off[1:])]).astype(int)

R = np.column_stack([Z[p]['reward'] for p in PRMS]).clip(1e-6, 1 - 1e-6)
L = np.log((1 - R) / R); V = (L - L.mean(0)) / L.std(0)
fused, mt = FU.lsml_continuous(*[V[:, j] for j in range(4)])
if np.corrcoef(fused, V.mean(1))[0, 1] < 0: fused = -fused
mean_z = V.mean(1)
native = np.column_stack([Z[p]['native_error_flag'] for p in PRMS])
rate = float(native.mean())


def answer_z(s):
    out = np.empty_like(s)
    for a, b in zip(off[:-1], off[1:]):
        x = s[a:b]; sd = x.std(); out[a:b] = (x - x.mean()) / sd if sd > 0 else 0.
    return out


def prmscore(flag):
    preds = [{'idx': k, 'labels': [int(not f) for f in flag[a:b]]} for k, a, b in zip(idx, off[:-1], off[1:])]
    r = PE.prmbench_evaluate(preds, meta)
    return 100 * float(r['total']['f1'] + r['total']['negative_f1']) / 2, r


arms = {NAMES[p]: (L[:, j], native[:, j]) for j, p in enumerate(PRMS)}
arms['L-SML(4)'] = (fused, fused > np.quantile(fused, 1 - rate))
arms['Mean-z(4)'] = (mean_z, mean_z > np.quantile(mean_z, 1 - rate))
out = {}
nc = ~ctrl
for name, (s, flag) in arms.items():
    az = answer_z(s)
    ps_nat, rr = prmscore(flag)
    ps_q80, _ = prmscore(az > np.quantile(az, .8))
    mx = np.array([s[a:b].max() for a, b in zip(off[:-1], off[1:])])
    within = []
    out[name] = dict(prmscore_native_or_quota=ps_nat, prmscore_q80=ps_q80, step_auc=roc_auc_score(y, s),
                     answer_auc_incl_controls=roc_auc_score(ans_y, mx), flag_rate=float(flag.mean()))
    print(f'{name:14s}', {k: round(v, 4) for k, v in out[name].items()}, flush=True)
C = np.cov(V.T); ev, evec = np.linalg.eigh(C)
wls, *_ = np.linalg.lstsq(V, fused, rcond=None)
diag = dict(eigenvalues=ev[::-1].round(4).tolist(), lead_eigvec=evec[:, -1].round(4).tolist(), K=int(mt['K']),
            groups=np.asarray(mt['c']).tolist(), effective_weights=(wls / np.abs(wls).sum()).round(4).tolist(),
            corr=np.corrcoef(V.T).round(3).tolist(),
            within_class_corr={nm: np.corrcoef(V[y == c].T).round(3).tolist() for c, nm in [(0, 'valid steps'), (1, 'error steps')]},
            n_answers=n_ans, n_steps=n_st, n_controls=int(ctrl.sum()), quota_rate=rate)
print(json.dumps(diag))
(W / 'out_check1').mkdir(exist_ok=True)
(W / 'out_check1/RESULTS_PRMBENCH.json').write_text(json.dumps(dict(rows=out, diag=diag), indent=1))

# Paired answer bootstrap of PRMScore (pooled TP/FP/TN/FN over non-control rows) and step AUC.
def conf(flag):
    c = np.zeros((n_ans, 4))
    for i, (k, a, b) in enumerate(zip(idx, off[:-1], off[1:])):
        if ctrl[i]: continue
        r = PE.eval_on_hallucination_step(M[k]['error_steps'], [int(not f) for f in flag[a:b]])
        c[i] = [r['f1_matrix'][q] for q in ('TP', 'FP', 'TN', 'FN')]
    return c
def ps(c):
    tp, fp, tn, fn = c.sum(0)
    f1 = 2 * tp / (2 * tp + fp + fn); nf1 = 2 * tn / (2 * tn + fn + fp)
    return 50 * (f1 + nf1)
rng = np.random.default_rng(20261214)
cl = conf(arms['L-SML(4)'][1]); c72 = conf(arms['Qwen-PRM-72B'][1]); c7 = conf(arms['Qwen-PRM-7B'][1])
print('check pooled', ps(cl), ps(c72))
ans_of = np.repeat(np.arange(n_ans), np.diff(off))
d72, d7, dauc = [], [], []
for _ in range(1000):
    b = rng.integers(0, n_ans, n_ans)
    d72.append(ps(cl[b]) - ps(c72[b])); d7.append(ps(cl[b]) - ps(c7[b]))
for _ in range(200):
    b = rng.integers(0, n_ans, n_ans); st = np.concatenate([np.arange(off[i], off[i + 1]) for i in b])
    dauc.append(roc_auc_score(y[st], fused[st]) - roc_auc_score(y[st], L[st, 0]))
boot = {'prmscore L-SML - 72B': [float(np.mean(d72)), *np.percentile(d72, [2.5, 97.5]).tolist()],
        'prmscore L-SML - 7B': [float(np.mean(d7)), *np.percentile(d7, [2.5, 97.5]).tolist()],
        'step_auc L-SML - 7B (best single)': [float(np.mean(dauc)), *np.percentile(dauc, [2.5, 97.5]).tolist()]}
print(boot)
res = json.loads((W / 'out_check1/RESULTS_PRMBENCH.json').read_text()); res['boot'] = boot
(W / 'out_check1/RESULTS_PRMBENCH.json').write_text(json.dumps(res, indent=1))
