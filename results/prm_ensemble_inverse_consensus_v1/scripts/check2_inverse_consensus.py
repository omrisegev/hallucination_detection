"""Check 2 (2026-12-14): inverse-consensus reward idea, offline on VPPO Stage A.

Question: among verifier-correct answers, does a LOW answer-level PRM score go with MORE judge-flagged wrong steps?
If yes, a reward that grows as the ensemble score falls ("reward rare correct solutions") also rewards flawed
reasoning with a lucky final answer.

Data (PC hd_collection_data/vppo_first_error_v1 = Drive cluster_results/vppo_first_error_v1/):
  rollouts/evaluator_only/labels.json  verifier label (math_verify) per rollout
  rollouts/answers.json                parsed steps
  prm/PRM_SCORES.json                  Qwen2.5-Math-PRM-7B step rewards (the only PRM run on Stage A)
  judge_v1/main/labels/claude-opus-main/shard_*.jsonl + judge_v1/private/ITEM_MAP.json
     main judge (Opus) on 1,584 items: 1,380 verifier-wrong + 204 verifier-correct (50 random questions,
     all their parsed correct rollouts; seed 20261205).
Answer-level PRM scores: min step reward (standard PRM aggregation), mean step reward, last-step reward.
"""
import json, glob
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

D = Path('/mnt/user-data/uploads/hd_collection_data/vppo_first_error_v1')
W = Path(__file__).resolve().parents[1]
OUT = W / 'out_check2'; OUT.mkdir(exist_ok=True)

lab = json.loads((D / 'rollouts/evaluator_only/labels.json').read_text())
ans = {a['uid']: a for a in json.loads((D / 'rollouts/answers.json').read_text())}
prm = json.loads((D / 'prm/PRM_SCORES.json').read_text())
imap = json.loads((D / 'judge_v1/private/ITEM_MAP.json').read_text())['main']
J = {}
for f in sorted(glob.glob(str(D / 'judge_v1/main/labels/claude-opus-main/shard_*.jsonl'))):
    for line in open(f):
        r = json.loads(line); J[imap[r['item_id']]] = r

rows = []
for uid, r in J.items():
    if not lab[uid]['correct']:
        continue
    rw = np.array(prm[uid]['rewards'], float); n = len(ans[uid]['steps'])
    assert len(rw) == n == r['n_steps'], (uid, len(rw), n, r['n_steps'])
    es = sorted(set(r['error_steps'] or []))
    rows.append(dict(uid=uid, q=uid.split('_')[0], n_steps=n, n_err=len(es), has_err=int(len(es) > 0),
                     self_corrected=bool(r.get('self_corrected')), err_type=r.get('first_error_type'),
                     conf=r.get('confidence'), min_r=rw.min(), mean_r=rw.mean(), last_r=rw[-1],
                     prm_flag08=int((rw < .8).any()), n_low=int((rw < .8).sum())))
N = len(rows)
q = np.array([r['q'] for r in rows]); y = np.array([r['has_err'] for r in rows]); ne = np.array([r['n_err'] for r in rows])
S = {k: np.array([r[k] for r in rows]) for k in ['min_r', 'mean_r', 'last_r']}
nst = np.array([r['n_steps'] for r in rows])
print('verifier-correct judged answers', N, 'questions', len(set(q)), 'with >=1 judge error', y.sum(),
      'error steps', ne.sum(), 'steps', nst.sum())

rng = np.random.default_rng(20261214); Q = np.unique(q); B = 2000
qidx = {qq: np.flatnonzero(q == qq) for qq in Q}
boots = [np.concatenate([qidx[qq] for qq in rng.choice(Q, len(Q))]) for _ in range(B)]


def ci(fn):
    v = fn(np.arange(N)); bs = []
    for idx in boots:
        try: bs.append(fn(idx))
        except ValueError: pass
    return [float(v), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


res = {'n_answers': N, 'n_questions': int(len(Q)), 'n_with_error': int(y.sum()), 'rate_with_error': float(y.mean()),
       'n_error_steps': int(ne.sum()), 'n_steps': int(nst.sum())}
# 1) pooled: low score -> flawed? AUC of (-score) for has_err; Spearman(score, n_err)
res['pooled'] = {}
for k, s in S.items():
    res['pooled'][k] = dict(auc_low_score_predicts_flawed=ci(lambda i: roc_auc_score(y[i], -s[i])),
                            spearman_score_vs_nerr=ci(lambda i: spearmanr(s[i], ne[i])[0]))
# 2) within question (the RL group): pairs (flawed, clean) inside the same question
def within_auc(s, idx=None):
    idx = np.arange(N) if idx is None else idx
    num = den = 0.
    qq_ = q[idx]; yy = y[idx]; ss = s[idx]
    for qq in np.unique(qq_):
        m = qq_ == qq; a = ss[m & (yy == 1)]; b = ss[m & (yy == 0)]
        if len(a) and len(b):
            num += np.sum(a[:, None] < b[None, :]) + .5 * np.sum(a[:, None] == b[None, :]); den += len(a) * len(b)
    return num / den, den
res['within_question'] = {}
for k, s in S.items():
    v, npairs = within_auc(s)
    res['within_question'][k] = dict(auc_low_score_predicts_flawed=ci(lambda i: within_auc(s, i)[0]), n_pairs=int(npairs))
# 3) terciles of min reward (pooled)
t = np.quantile(S['min_r'], [1 / 3, 2 / 3]); bins = np.digitize(S['min_r'], t)
res['terciles_min_r'] = [dict(range=[float(S['min_r'][bins == b].min()), float(S['min_r'][bins == b].max())],
                              n=int((bins == b).sum()), rate_flawed=float(y[bins == b].mean()),
                              mean_err_steps=float(ne[bins == b].mean())) for b in range(3)]
# 4) simulate the proposed reward among correct answers of each question:
#    bonus_i = rank-based inverse score inside the question's correct answers (lowest score -> largest bonus), mean 1.
#    Share of the bonus that goes to flawed answers vs their share of answers.
def bonus_share(s, idx=None):
    idx = np.arange(N) if idx is None else idx
    tot = fl = 0.; cnt = flc = 0
    qq_ = q[idx]; yy = y[idx]; ss = s[idx]
    for qq in np.unique(qq_):
        m = np.flatnonzero(qq_ == qq)
        if len(m) < 2: continue
        r = np.argsort(np.argsort(-ss[m], kind='stable'), kind='stable')   # 0 = highest score
        bonus = (r + 1) / (r + 1).mean()                                    # lowest score -> largest bonus
        tot += bonus.sum(); fl += bonus[yy[m] == 1].sum(); cnt += len(m); flc += int(yy[m].sum())
    return fl / tot / (flc / cnt)
res['bonus_ratio_flawed'] = {k: ci(lambda i: bonus_share(s, i)) for k, s in S.items()}
# 5) does the PRM's own threshold separate them? PRM@0.8 flags among correct answers
pf = np.array([r['prm_flag08'] for r in rows])
res['prm_flag08'] = dict(rate_flag_in_flawed=float(pf[y == 1].mean()), rate_flag_in_clean=float(pf[y == 0].mean()))
res['flawed_types'] = {t_: int(sum(1 for r in rows if r['has_err'] and r['err_type'] == t_)) for t_ in set(r['err_type'] for r in rows if r['has_err'])}
res['flawed_self_corrected'] = int(sum(1 for r in rows if r['has_err'] and r['self_corrected']))
print(json.dumps(res, indent=1))
(OUT / 'RESULTS.json').write_text(json.dumps(res, indent=1))
np.savez(OUT / 'ROWS.npz', uid=[r['uid'] for r in rows], q=q, has_err=y, n_err=ne, n_steps=nst, **S)
