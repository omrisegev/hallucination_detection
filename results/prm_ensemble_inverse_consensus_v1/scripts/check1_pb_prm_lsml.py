"""Check 1 (2026-12-14): L-SML over the 4 PRMs only (no telemetry) on ProcessBench.

Views: per-step error logit of each PRM (arm__PRM = logit(1 - reward), from the frozen PB cells of
claude/pb-first-error-rule-2026-11-10). No labels are used to fit anything.
Arms: each single PRM (native p_err > .5), L-SML(4) (fusion_utils.lsml_continuous, snapshot), and the
equal-weight mean of the z-scored views (reference for 'SML lift').
Metrics:
  * first-error AUC: positives = gold first-error steps; negatives = known-clean steps (steps before the
    first error + all steps of correct answers); steps after the first error are excluded (no label).
  * within-answer first-error AUC: same, but only pairs inside one erroneous answer (first error vs earlier steps).
  * answer AUC: answer risk = max step score; positive = answer has an error.
  * ProcessBench F1 (official: per-subset harmonic mean of error-answer exact match and correct-answer accuracy).
  * SLA (Mind the Gap): exact first-error match on erroneous answers, forced (first flag, else argmax score).
Threshold for ensembles (label-free): flag-rate quota = mean step flag rate of the 4 PRMs at p_err > .5.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / 'lib'))
import fusion_utils_snapshot as FU  # noqa: E402

PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
NAMES = {'qwen_prm_7b': 'Qwen-PRM-7B', 'qwen_prm_72b': 'Qwen-PRM-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')
GOLD = {g['uid']: g for g in json.loads((W / 'data/processbench_gold.json').read_text())}
OUT = W / 'out_check1'; OUT.mkdir(exist_ok=True)

Z = {p: np.load(W / f'data/PB_{p}.npz') for p in PRMS}
ids = Z[PRMS[0]]['ids']; off = Z[PRMS[0]]['off']
for p in PRMS:
    assert np.array_equal(Z[p]['ids'], ids) and np.array_equal(Z[p]['off'], off)
n_ans, n_st = len(ids), int(off[-1])
lab = np.array([GOLD[u]['label'] for u in ids]); sub = np.array([GOLD[u]['subset'] for u in ids])
ans_of = np.repeat(np.arange(n_ans), np.diff(off)); pos_in = np.arange(n_st) - off[ans_of]
fe = lab[ans_of]
y_step = np.full(n_st, -1)                       # -1 = unlabeled (after first error)
y_step[(fe < 0) | (pos_in < fe)] = 0
y_step[(fe >= 0) & (pos_in == fe)] = 1

L = np.column_stack([Z[p]['arm__PRM'] for p in PRMS])         # error logits
Pe = np.column_stack([Z[p]['arm__PRMPROB'] for p in PRMS])    # error probabilities
V = (L - L.mean(0)) / L.std(0)

fused, meta = FU.lsml_continuous(*[V[:, j] for j in range(4)])
if np.corrcoef(fused, V.mean(1))[0, 1] < 0:   # label-free sign: agree with the mean view
    fused = -fused
mean_z = V.mean(1)


def first_flag(flag):
    out = np.full(n_ans, -1)
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        f = np.flatnonzero(flag[a:b])
        if len(f): out[i] = f[0]
    return out


def forced(flag, s):
    pr = first_flag(flag)
    return np.array([pr[i] if pr[i] >= 0 else int(np.argmax(s[a:b])) for i, (a, b) in enumerate(zip(off[:-1], off[1:]))])


def pb_f1(pred, lab=lab, sub=sub):
    f = []
    for s_ in SUBSETS:
        m = sub == s_; e = m & (lab >= 0); c = m & (lab < 0)
        ea = 100 * np.mean(pred[e] == lab[e]); ca = 100 * np.mean(pred[c] == -1)
        f.append(2 * ea * ca / (ea + ca) if ea + ca else 0.)
    return float(np.mean(f))


def sla(pred, lab=lab, sub=sub):
    return float(np.mean([100 * np.mean(pred[(sub == s_) & (lab >= 0)] == lab[(sub == s_) & (lab >= 0)]) for s_ in SUBSETS]))


def fe_auc(s):
    m = y_step >= 0
    return roc_auc_score(y_step[m], s[m])


def fe_auc_within(s):
    num = den = 0.
    for i in np.flatnonzero(lab > 0):
        a = off[i]; k = lab[i]
        num += np.sum(s[a + k] > s[a:a + k]) + .5 * np.sum(s[a + k] == s[a:a + k]); den += k
    return num / den


def ans_auc(s):
    mx = np.array([s[a:b].max() for a, b in zip(off[:-1], off[1:])])
    return roc_auc_score((lab >= 0).astype(int), mx)


rate = float(np.mean(Pe > .5))
def quota_flag(s): return s > np.quantile(s, 1 - rate)

arms = {NAMES[p]: (L[:, j], Pe[:, j] > .5) for j, p in enumerate(PRMS)}
arms['L-SML(4)'] = (fused, quota_flag(fused))
arms['Mean-z(4)'] = (mean_z, quota_flag(mean_z))

rng = np.random.default_rng(20261214)
B = 1000
boot_idx = [rng.integers(0, n_ans, n_ans) for _ in range(B)]

rows = {}
for name, (s, flag) in arms.items():
    pred = first_flag(flag); loc = forced(flag, s)
    rows[name] = dict(fe_auc=fe_auc(s), fe_auc_within=fe_auc_within(s), answer_auc=ans_auc(s),
                      pb_f1=pb_f1(pred), sla_official=sla(pred), sla_mtg=sla(loc), step_flag_rate=float(flag.mean()))
    print(f'{name:14s}', {k: round(v, 4) for k, v in rows[name].items()}, flush=True)

# Paired answer bootstrap: L-SML minus best single PRM (Qwen-PRM-72B) and minus Qwen-PRM-7B, for F1/SLA/answer AUC.
def per_answer_arrays(name):
    s, flag = arms[name]
    pred = first_flag(flag); loc = forced(flag, s)
    mx = np.array([s[a:b].max() for a, b in zip(off[:-1], off[1:])])
    return pred, loc, mx

def boot_delta(a, b):
    pa, la, ma = per_answer_arrays(a); pb, lb, mb = per_answer_arrays(b)
    yy = (lab >= 0).astype(int); d = {'pb_f1': [], 'sla_mtg': [], 'answer_auc': []}
    for idx in boot_idx[:500]:
        l_, s_ = lab[idx], sub[idx]
        d['pb_f1'].append(pb_f1(pa[idx], l_, s_) - pb_f1(pb[idx], l_, s_)); d['sla_mtg'].append(sla(la[idx], l_, s_) - sla(lb[idx], l_, s_))
        d['answer_auc'].append(roc_auc_score(yy[idx], ma[idx]) - roc_auc_score(yy[idx], mb[idx]))
    return {k: [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()}

deltas = {f'L-SML(4) - {b}': boot_delta('L-SML(4)', b) for b in ['Qwen-PRM-72B', 'Qwen-PRM-7B', 'Mean-z(4)']}
for k, v in deltas.items(): print(k, {kk: [round(x, 3) for x in vv] for kk, vv in v.items()})

# SML diagnostics (label-free) + conditional-independence check (uses gold labels, diagnosis only)
C = np.cov(V.T)
ev, evec = np.linalg.eigh(C); ev, evec = ev[::-1], evec[:, ::-1]
off_mask = ~np.eye(4, dtype=bool)
# rank-1 fit of the off-diagonal (Parisi et al.): C_ij ~ v_i v_j for i != j
v = np.sqrt(np.abs(evec[:, 0] * ev[0])); v *= np.sign(evec[:, 0]) if evec[:, 0].sum() > 0 else -np.sign(evec[:, 0])
for _ in range(200):
    for i in range(4):
        js = [j for j in range(4) if j != i]
        v[i] = np.dot(C[i, js], v[js]) / np.dot(v[js], v[js])
R1 = np.outer(v, v); resid = C[off_mask] - R1[off_mask]
lab_known = y_step >= 0
cond = {}
for cls, nm in [(0, 'clean steps'), (1, 'first-error steps')]:
    m = y_step == cls
    cond[nm] = np.corrcoef(V[m].T).round(3).tolist()
diag = dict(
    n_answers=n_ans, n_steps=n_st, n_known_steps=int(lab_known.sum()), n_first_error=int((y_step == 1).sum()),
    corr_all_steps=np.corrcoef(V.T).round(3).tolist(), eigenvalues=ev.round(4).tolist(),
    eig_share_first=float(ev[0] / ev.sum()), lead_eigvec=evec[:, 0].round(4).tolist(),
    rank1_loadings=v.round(4).tolist(), rank1_offdiag_rmse=float(np.sqrt(np.mean(resid ** 2))),
    lsml_K=int(meta['K']), lsml_groups=np.asarray(meta['c']).tolist(),
    lsml_group_weights=[[np.asarray(i).tolist(), np.asarray(w).round(4).tolist()] for i, w in meta['group_weights']],
    lsml_cross_weights=np.asarray(meta['cross_weights']).round(4).tolist(), lsml_degenerate=bool(meta['degenerate']),
    lsml_effective_weights=None, within_class_corr=cond, quota_step_rate=rate)
# effective linear weights of fused score on V (least squares; exact when L-SML is linear)
wls, *_ = np.linalg.lstsq(V, fused, rcond=None)
diag['lsml_effective_weights'] = (wls / np.abs(wls).sum()).round(4).tolist()
diag['lsml_linear_fit_r2'] = float(1 - np.var(fused - V @ wls) / np.var(fused))
print(json.dumps({k: diag[k] for k in ['eigenvalues', 'eig_share_first', 'lead_eigvec', 'lsml_K', 'lsml_groups',
                                       'lsml_effective_weights', 'rank1_offdiag_rmse', 'within_class_corr']}, indent=0))

# Answer-level L-SML (views = max step logit per answer), as a second answer-level arm
Amax = np.column_stack([[L[a:b, j].max() for a, b in zip(off[:-1], off[1:])] for j in range(4)])
Av = (Amax - Amax.mean(0)) / Amax.std(0)
fa, ma_ = FU.lsml_continuous(*[Av[:, j] for j in range(4)])
if np.corrcoef(fa, Av.mean(1))[0, 1] < 0: fa = -fa
yy = (lab >= 0).astype(int)
ans_level = {'L-SML(4) answer-level views': roc_auc_score(yy, fa), 'Mean-z answer-level views': roc_auc_score(yy, Av.mean(1))}
ans_level.update({NAMES[p]: roc_auc_score(yy, Amax[:, j]) for j, p in enumerate(PRMS)})
ae, aev = np.linalg.eigh(np.cov(Av.T))
diag['answer_level'] = dict(auc=ans_level, eigenvalues=ae[::-1].round(4).tolist(), lead_eigvec=aev[:, -1].round(4).tolist(),
                            K=int(ma_['K']), groups=np.asarray(ma_['c']).tolist(),
                            corr=np.corrcoef(Av.T).round(3).tolist(),
                            within_class_corr={nm: np.corrcoef(Av[yy == c].T).round(3).tolist() for c, nm in [(0, 'correct'), (1, 'erroneous')]})
print('answer-level', {k: round(v, 4) for k, v in ans_level.items()}, 'K', ma_['K'], ma_['c'])

per_subset = {}
for name in ['L-SML(4)', 'Qwen-PRM-72B', 'Qwen-PRM-7B']:
    s, flag = arms[name]; pred = first_flag(flag)
    per_subset[name] = {}
    for s_ in SUBSETS:
        m = sub == s_; e = m & (lab >= 0); c = m & (lab < 0)
        ea = 100 * np.mean(pred[e] == lab[e]); ca = 100 * np.mean(pred[c] == -1)
        per_subset[name][s_] = dict(err_acc=ea, cor_acc=ca, F1=2 * ea * ca / (ea + ca))
(OUT / 'RESULTS.json').write_text(json.dumps(dict(rows=rows, deltas=deltas, diag=diag, per_subset=per_subset), indent=1))
np.savez_compressed(OUT / 'SCORES.npz', ids=ids, off=off, lsml=fused, mean_z=mean_z, V=V.astype(np.float32), y_step=y_step)
