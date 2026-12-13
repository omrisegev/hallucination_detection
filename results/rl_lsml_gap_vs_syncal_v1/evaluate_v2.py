"""Offline: TELE16 L-SML R0 + GAP vs SynCal-simple vs PRM@0.8 on verifier-wrong VPPO Stage A rollouts (B-self telemetry).
Reference: main judge (claude-opus-main) error_steps / first_error_step (0-based). CPU only."""
import json, glob, sys
import numpy as np
from collections import defaultdict
from sklearn.metrics import roc_auc_score

D = '/mnt/user-data/uploads/hd_collection_data/vppo_first_error_v1/'
OUT = sys.argv[1]
S = np.load('/home/user/work/SCORES_lsml_r0.npz')
uids, off = S['uids'], S['off']
assert (S['original_index'] == np.concatenate([np.arange(b - a) for a, b in zip(off[:-1], off[1:])])).all()
VER = json.load(open(D + 'rollouts/evaluator_only/labels.json'))
IM = json.load(open(D + 'judge_v1/private/ITEM_MAP.json'))['main']
JL = {}
for f in sorted(glob.glob(D + 'judge_v1/main/labels/claude-opus-main/*.jsonl')):
    for l in open(f):
        x = json.loads(l); JL[IM[x['item_id']]] = x
PRM = json.load(open(D + 'prm/PRM_SCORES.json'))
JREF = json.load(open(D + 'judge_v1/JUDGE_REFERENCE.json'))['ref']
TAU = 1.6965125457137151

# ---- population: verifier-wrong, judged, in telemetry
rows = []  # answer index list
for i, u in enumerate(uids):
    if VER[u]['correct'] or u not in JL: continue
    K = off[i + 1] - off[i]
    assert len(PRM[u]['rewards']) == K, u
    rows.append(i)
rows = np.array(rows)
sel = np.concatenate([np.arange(off[i], off[i + 1]) for i in rows])
o = np.r_[0, np.cumsum([off[i + 1] - off[i] for i in rows])]
A_uid = uids[rows]; A_q = np.array([u.split('_')[0] for u in A_uid])
y = np.zeros(o[-1], bool)
for a, u in enumerate(A_uid):
    K = o[a + 1] - o[a]
    for k in JL[u]['error_steps']:
        if 0 <= k < K: y[o[a] + k] = True
fe = np.array([JREF[u]['first_error'] if u in JREF else -1 for u in A_uid])   # -1 = judged clean
risk = np.concatenate([1 - np.asarray(PRM[u]['rewards'], float) for u in A_uid])
SC = {'LSML_GAP': S['s1'][sel], 'LSML_THR': S['s1'][sel], 'SynCal': S['G'][sel], 'PRM': risk}
GAP = S['gap'][sel]
NATIVE = {'LSML_GAP': GAP, 'LSML_THR': S['s1'][sel] > 0,   # LSML_THR native = above answer mean (label-free default)
          'SynCal': S['G'][sel] > TAU, 'PRM': risk > 0.2}   # PRM: reward < 0.8
print('answers', len(rows), 'questions', len(set(A_q)), 'steps', o[-1], 'error steps', int(y.sum()),
      'judged clean', int((fe < 0).sum()))

def flags_at(arm, t):
    s = SC[arm]
    return (GAP & (s > t)) if arm == 'LSML_GAP' else (s > t)

def prf(f, m=None):
    m = np.ones_like(f) if m is None else m
    tp = (f & y & m).sum(); fp = (f & ~y & m).sum(); fn = (~f & y & m).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)

def first_pred(f):
    p = np.full(len(rows), -1)
    for a in range(len(rows)):
        w = np.flatnonzero(f[o[a]:o[a + 1]])
        if len(w): p[a] = w[0]
    return p

step_q = np.repeat(A_q, np.diff(o))
def cands(arm, m):
    s = SC[arm][m]
    if arm == 'LSML_GAP': s = s[GAP[m]]
    return np.r_[-np.inf, np.unique(np.quantile(s, np.linspace(0, 1, 201)))]

# ---- CV threshold (5 folds by question)
Q = np.unique(A_q); rng = np.random.default_rng(20261213); perm = rng.permutation(Q)
fold = {q: i % 5 for i, q in enumerate(perm)}
step_fold = np.array([fold[q] for q in step_q])
CV, TH, ORACLE = {}, {}, {}
for arm in SC:
    f = np.zeros(o[-1], bool); TH[arm] = []
    for k in range(5):
        tr = step_fold != k
        best = max(cands(arm, tr), key=lambda t: prf(flags_at(arm, t), tr)[0])
        TH[arm].append(float(best))
        f[~tr] = flags_at(arm, best)[~tr]
    CV[arm] = f
    allc = cands(arm, np.ones(o[-1], bool))
    tb = max(allc, key=lambda t: prf(flags_at(arm, t))[0])
    ORACLE[arm] = (float(tb), prf(flags_at(arm, tb)))

# ---- per-answer metrics
def auc_ans(arm):
    d = {}
    for a in range(len(rows)):
        yy = y[o[a]:o[a + 1]]
        if 0 < yy.sum() < len(yy): d[a] = roc_auc_score(yy, SC[arm][o[a]:o[a + 1]])
    return d
def auc_q(arm):
    d = {}
    for q in Q:
        m = step_q == q
        if 0 < y[m].sum() < m.sum(): d[q] = roc_auc_score(y[m], SC[arm][m])
    return d

has_fe = fe >= 0
R = dict(population=dict(answers=int(len(rows)), questions=int(len(Q)), steps=int(o[-1]), error_steps=int(y.sum()),
                         judged_clean=int((~has_fe).sum()), answers_with_first_error=int(has_fe.sum())),
         arms={}, cv_thresholds=TH, diffs={})
AUC = {a: auc_ans(a) for a in SC}; AUCQ = {a: auc_q(a) for a in SC}
FE = {}
for arm in SC:
    r = {}
    r['auc_within_answer'] = float(np.mean(list(AUC[arm].values()))); r['n_auc'] = len(AUC[arm])
    r['auc_within_question'] = float(np.mean(list(AUCQ[arm].values()))); r['n_auc_q'] = len(AUCQ[arm])
    for name, f in (('native', NATIVE[arm]), ('cv', CV[arm])):
        F1, P, Rc = prf(f)
        p = first_pred(f)
        FE[(arm, name)] = (p == fe).astype(float)
        r[name] = dict(f1=F1, precision=P, recall=Rc, flag_rate=float(f.mean()),
                       first_error_exact=float((p[has_fe] == fe[has_fe]).mean()),
                       first_error_exact_all=float((p == fe).mean()),
                       no_flag_rate=float((p == -1).mean()),
                       early_rate=float(((p >= 0) & (p < fe))[has_fe].mean()),
                       late_rate=float(((p > fe) | (p == -1))[has_fe].mean()))
    r['oracle_in_sample'] = dict(threshold=ORACLE[arm][0], f1=ORACLE[arm][1][0], precision=ORACLE[arm][1][1],
                                 recall=ORACLE[arm][1][2])
    R['arms'][arm] = r

# ---- paired bootstrap by question
qa = defaultdict(list)
for a, q in enumerate(A_q): qa[q].append(a)
def boot(fun, n=2000, seed=0):
    rg = np.random.default_rng(seed); out = []
    for _ in range(n):
        out.append(fun(rg.choice(Q, len(Q))))
    return out
def stat_auc(arm, qs):
    v = [AUC[arm][a] for q in qs for a in qa[q] if a in AUC[arm]]; return np.mean(v)
def stat_f1(f, qs):
    m = np.isin(step_q, qs)  # not multiplicity-aware; use counts instead
    cnt = defaultdict(int)
    return None
# step-level F1 with question multiplicity: precompute per-question tp/fp/fn
def qcounts(f):
    c = {}
    for q in Q:
        m = step_q == q
        c[q] = np.array([(f & y & m).sum(), (f & ~y & m).sum(), (~f & y & m).sum()])
    return c
QC = {(arm, n): qcounts(f) for arm in SC for n, f in (('native', NATIVE[arm]), ('cv', CV[arm]))}
def f1_from(c, qs):
    t = sum(c[q] for q in qs); return 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
def fe_from(arm, n, qs):
    v = [FE[(arm, n)][a] for q in qs for a in qa[q] if has_fe[a]]; return np.mean(v)
for base, other in (('LSML_GAP', 'SynCal'), ('LSML_GAP', 'PRM'), ('LSML_THR', 'SynCal'), ('LSML_THR', 'LSML_GAP'), ('LSML_THR', 'PRM')):
    d = {}
    for mt, fun, pt in (
        ('auc_within_answer', lambda qs: stat_auc(base, qs) - stat_auc(other, qs), None),
        ('f1_native', lambda qs: f1_from(QC[(base, 'native')], qs) - f1_from(QC[(other, 'native')], qs), None),
        ('f1_cv', lambda qs: f1_from(QC[(base, 'cv')], qs) - f1_from(QC[(other, 'cv')], qs), None),
        ('first_error_native', lambda qs: fe_from(base, 'native', qs) - fe_from(other, 'native', qs), None),
        ('first_error_cv', lambda qs: fe_from(base, 'cv', qs) - fe_from(other, 'cv', qs), None)):
        b = boot(fun)
        d[mt] = [float(fun(Q)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    R['diffs'][f'{base} - {other}'] = d
# CV vs native within LSML
b = boot(lambda qs: f1_from(QC[('LSML_GAP', 'cv')], qs) - f1_from(QC[('LSML_GAP', 'native')], qs))
R['diffs']['LSML_GAP cv - native f1'] = [float(f1_from(QC[('LSML_GAP', 'cv')], Q) - f1_from(QC[('LSML_GAP', 'native')], Q)),
                                         float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

# ---- caveat check: drop answers the judge calls clean or whose final answer matches the reference
clean_like = np.array([(fe[a] < 0) or bool(JL[u].get('final_answer_matches_reference')) for a, u in enumerate(A_uid)])
m_keep = np.repeat(~clean_like, np.diff(o))
R['sensitivity_drop_clean_like'] = dict(n_dropped=int(clean_like.sum()), arms={
    arm: dict(auc_within_answer=float(np.mean([v for a, v in AUC[arm].items() if not clean_like[a]])),
              f1_native=prf(NATIVE[arm], m_keep)[0], f1_cv=prf(CV[arm], m_keep)[0]) for arm in SC})
# GAP count stats
R['gap_stats'] = dict(mean_flags_per_answer=float(GAP.sum() / len(rows)), mean_steps=float(o[-1] / len(rows)),
                      mean_error_steps=float(y.sum() / len(rows)))
# save curves for plots
np.savez(OUT + '/EVAL_ARRAYS.npz', y=y, o=o, A_uid=A_uid, fe=fe, gap=GAP, **{f's_{k}': v for k, v in SC.items()},
         **{f'cv_{k}': v for k, v in CV.items()}, **{f'nat_{k}': v for k, v in NATIVE.items()})
json.dump(R, open(OUT + '/RESULTS.json', 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
