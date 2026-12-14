"""Check 3 (2026-12-14, Omri): L-SML ensemble of PRM-72B, PURE, RLHFlow + the TELE16 telemetry of each PRM's
own backbone (3 x 16 channels). CPU only, no labels in any fit or threshold.

Views (51): z-scored logit(1 - reward) of each PRM (global scale) + the stored N16 channels of each backbone
(answer-z, semantic orientation of the pipeline = TELE16 R0 input). Same representation on both benchmarks
(PRMBench has only the answer-z channels).
Arms: each PRM alone (native reward < .5), L-SML(3 PRMs), L-SML(3 PRMs + 48 telemetry channels).
Ensemble flag rule: quota = mean native flag rate of the 3 PRMs.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / 'lib'))
import fusion_utils_snapshot as FU  # noqa: E402
import prmbench_eval_snapshot as PE  # noqa: E402

PRMS = ['qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
NAMES = {'qwen_prm_72b': 'Qwen-PRM-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')
OUT = W / 'out_check3'; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261214)


def lsml(V):
    f, m = FU.lsml_continuous(*[V[:, j] for j in range(V.shape[1])])
    if np.corrcoef(f, V.mean(1))[0, 1] < 0: f = -f
    w, *_ = np.linalg.lstsq(V, f, rcond=None)
    return f, m, w


def zs(X): return (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)


def diag_of(m, w, n_prm):
    aw = np.abs(w) / np.abs(w).sum()
    return dict(K=int(m['K']), groups=np.asarray(m['c']).tolist(), prm_weight_share=float(aw[:n_prm].sum()),
                prm_weights=aw[:n_prm].round(4).tolist(),
                tele_weight_share_by_backbone=[float(aw[n_prm + 16 * i:n_prm + 16 * (i + 1)].sum()) for i in range(3)] if len(w) > n_prm else None)


def maxper(s, off): return np.array([s[a:b].max() for a, b in zip(off[:-1], off[1:])])


# ---------------- ProcessBench ----------------
G = {g['uid']: g for g in json.loads((W / 'data/processbench_gold.json').read_text())}
Z = {p: np.load(W / f'data/PB_{p}.npz') for p in PRMS}
ids = Z[PRMS[0]]['ids']; off = Z[PRMS[0]]['off']
for p in PRMS: assert np.array_equal(Z[p]['ids'], ids) and np.array_equal(Z[p]['off'], off)
lab = np.array([G[u]['label'] for u in ids]); sub = np.array([G[u]['subset'] for u in ids])
n_ans, n_st = len(ids), int(off[-1])
ans_of = np.repeat(np.arange(n_ans), np.diff(off)); pos = np.arange(n_st) - off[ans_of]; fe = lab[ans_of]
ys = np.full(n_st, -1); ys[(fe < 0) | (pos < fe)] = 0; ys[(fe >= 0) & (pos == fe)] = 1
L = np.column_stack([Z[p]['arm__PRM'] for p in PRMS]); Pe = np.column_stack([Z[p]['arm__PRMPROB'] for p in PRMS])
T = np.column_stack([Z[p]['N16'] for p in PRMS]).astype(float)
rate = float((Pe > .5).mean())


def first_flag(flag):
    o = np.full(n_ans, -1)
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        f = np.flatnonzero(flag[a:b])
        if len(f): o[i] = f[0]
    return o


def forced(flag, s):
    pr = first_flag(flag)
    return np.array([pr[i] if pr[i] >= 0 else int(np.argmax(s[a:b])) for i, (a, b) in enumerate(zip(off[:-1], off[1:]))])


def f1(pred, lab=lab, sub=sub):
    r = []
    for s_ in SUBSETS:
        m = sub == s_; e = m & (lab >= 0); c = m & (lab < 0)
        ea = 100 * np.mean(pred[e] == lab[e]); ca = 100 * np.mean(pred[c] == -1); r.append(2 * ea * ca / (ea + ca) if ea + ca else 0.)
    return float(np.mean(r))


def sla(pred, lab=lab, sub=sub):
    return float(np.mean([100 * np.mean(pred[(sub == s_) & (lab >= 0)] == lab[(sub == s_) & (lab >= 0)]) for s_ in SUBSETS]))


V3 = zs(L); V51 = zs(np.column_stack([L, T]))
f3, m3, w3 = lsml(V3); f51, m51, w51 = lsml(V51)
arms = {NAMES[p]: (L[:, j], Pe[:, j] > .5) for j, p in enumerate(PRMS)}
arms['L-SML(3 PRMs)'] = (f3, f3 > np.quantile(f3, 1 - rate))
arms['L-SML(3 PRMs + 48 tele)'] = (f51, f51 > np.quantile(f51, 1 - rate))
pb = {}
P = {}
for nm, (s, fl) in arms.items():
    pr = first_flag(fl); lo = forced(fl, s); mx = maxper(s, off); P[nm] = (pr, lo, mx)
    pb[nm] = dict(pb_f1=f1(pr), sla_mtg=sla(lo), fe_auc=roc_auc_score(ys[ys >= 0], s[ys >= 0]),
                  answer_auc=roc_auc_score((lab >= 0).astype(int), mx), step_flag_rate=float(fl.mean()))
    print('PB', f'{nm:26s}', {k: round(v, 4) for k, v in pb[nm].items()}, flush=True)
yy = (lab >= 0).astype(int)
pb_boot = {}
for a, b in [('L-SML(3 PRMs + 48 tele)', 'Qwen-PRM-72B'), ('L-SML(3 PRMs + 48 tele)', 'L-SML(3 PRMs)'), ('L-SML(3 PRMs)', 'Qwen-PRM-72B')]:
    d = {'pb_f1': [], 'sla_mtg': [], 'answer_auc': []}
    for _ in range(500):
        i = rng.integers(0, n_ans, n_ans)
        d['pb_f1'].append(f1(P[a][0][i], lab[i], sub[i]) - f1(P[b][0][i], lab[i], sub[i]))
        d['sla_mtg'].append(sla(P[a][1][i], lab[i], sub[i]) - sla(P[b][1][i], lab[i], sub[i]))
        d['answer_auc'].append(roc_auc_score(yy[i], P[a][2][i]) - roc_auc_score(yy[i], P[b][2][i]))
    pb_boot[f'{a} - {b}'] = {k: [float(np.mean(v)), *np.percentile(v, [2.5, 97.5]).tolist()] for k, v in d.items()}
    print(a, '-', b, {k: [round(x, 3) for x in v] for k, v in pb_boot[f'{a} - {b}'].items()})
pb_diag = {'L-SML(3 PRMs)': diag_of(m3, w3, 3), 'L-SML(3 PRMs + 48 tele)': diag_of(m51, w51, 3)}
print(json.dumps(pb_diag))

# ---------------- PRMBench ----------------
S = Path('/mnt/user-data/uploads/hd_collection_data/prmbench')
meta = json.loads((W / 'data/prmbench_meta.json').read_text())['rows']; M = {m['idx']: m for m in meta}
SC = {p: np.load(S / f'ABL5_SCORES_{p}.npz') for p in PRMS}; CH = {p: np.load(S / f'ABL5_CHANNELS_{p}.npz') for p in PRMS}
rid = SC[PRMS[0]]['row_ids']; offb = SC[PRMS[0]]['offsets']
for p in PRMS:
    assert np.array_equal(SC[p]['row_ids'], rid) and np.array_equal(CH[p]['row_ids'], rid) and np.array_equal(CH[p]['offsets'], offb)
classes = sorted(set(m['classification'] for m in meta), key=len, reverse=True)
idx = []
for r in rid:
    k = next(k_ for k_ in [r.split('_', 1)[1], r] + [r[len(c) + 1:] for c in classes if r.startswith(c + '_')] if k_ in M)
    idx.append(k)
nb = len(idx); yb = np.zeros(int(offb[-1]), int)
for i, k in enumerate(idx):
    for s_ in M[k]['error_steps']:
        if 1 <= s_ <= offb[i + 1] - offb[i]: yb[offb[i] + s_ - 1] = 1
ctrl = np.array([M[k]['classification'] == 'correct' for k in idx])
Rw = np.column_stack([SC[p]['reward'] for p in PRMS]).clip(1e-6, 1 - 1e-6); Lb = np.log((1 - Rw) / Rw)
Tb = np.column_stack([CH[p]['channels__N16'] for p in PRMS]).astype(float)
nat = np.column_stack([SC[p]['native_error_flag'] for p in PRMS]); rateb = float(nat.mean())
g3, n3, u3 = lsml(zs(Lb)); g51, n51, u51 = lsml(zs(np.column_stack([Lb, Tb])))


def conf(flag):
    c = np.zeros((nb, 4))
    for i, (k, a, b) in enumerate(zip(idx, offb[:-1], offb[1:])):
        if ctrl[i]: continue
        r = PE.eval_on_hallucination_step(M[k]['error_steps'], [int(not f) for f in flag[a:b]])
        c[i] = [r['f1_matrix'][q] for q in ('TP', 'FP', 'TN', 'FN')]
    return c


def ps(c):
    tp, fp, tn, fn = c.sum(0); return 50 * (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp))


barms = {NAMES[p]: (Lb[:, j], nat[:, j]) for j, p in enumerate(PRMS)}
barms['L-SML(3 PRMs)'] = (g3, g3 > np.quantile(g3, 1 - rateb))
barms['L-SML(3 PRMs + 48 tele)'] = (g51, g51 > np.quantile(g51, 1 - rateb))
ansy = np.array([yb[a:b].any() for a, b in zip(offb[:-1], offb[1:])]).astype(int)
prmb, CF = {}, {}
for nm, (s, fl) in barms.items():
    CF[nm] = conf(fl)
    prmb[nm] = dict(prmscore=ps(CF[nm]), step_auc=roc_auc_score(yb, s), answer_auc=roc_auc_score(ansy, maxper(s, offb)), flag_rate=float(fl.mean()))
    print('PRMB', f'{nm:26s}', {k: round(v, 4) for k, v in prmb[nm].items()}, flush=True)
prmb_boot = {}
for a, b in [('L-SML(3 PRMs + 48 tele)', 'Qwen-PRM-72B'), ('L-SML(3 PRMs + 48 tele)', 'L-SML(3 PRMs)'), ('L-SML(3 PRMs)', 'Qwen-PRM-72B')]:
    d = [ps(CF[a][i]) - ps(CF[b][i]) for i in (rng.integers(0, nb, nb) for _ in range(1000))]
    prmb_boot[f'{a} - {b}'] = [float(np.mean(d)), *np.percentile(d, [2.5, 97.5]).tolist()]
    print(a, '-', b, [round(x, 3) for x in prmb_boot[f'{a} - {b}']])
prmb_diag = {'L-SML(3 PRMs)': diag_of(n3, u3, 3), 'L-SML(3 PRMs + 48 tele)': diag_of(n51, u51, 3)}
print(json.dumps(prmb_diag))
(OUT / 'RESULTS.json').write_text(json.dumps(dict(pb=pb, pb_boot=pb_boot, pb_diag=pb_diag, prmbench=prmb, prmbench_boot=prmb_boot,
                                                  prmbench_diag=prmb_diag, quota_rate_pb=rate, quota_rate_prmb=rateb), indent=1))
