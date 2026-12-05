"""Stage A metrics (CPU, evaluator). Arms: A = PRM@0.8 (prm_score.py), B = SynCal-simple first-error rule
(JSON {uid: first_error, -1 = no error found}). Population: wrong, parsed, solvable rollouts with an MC
reference (status ok). Indices are 0-based steps.
M1 exact      pred == ref
M2 not-more   pred == -1 or pred <= ref  (VPPO rewards steps [0, pred): no real error rewarded)
M3 credit     mean of min(pred', ref) / ref over ref > 0, pred' = 0 when pred == -1 (good-prefix share rewarded)
M4 no-error   pred == -1
Paired bootstrap over questions (2000 draws) for B - A. Go rule (pre-declared 2026-12-05):
B.M2 >= A.M2 - 5 points AND B.M3 >= 0.8 * A.M3.
python metrics.py --mc MC_REFERENCE.json --prm PRM_SCORES.json --syncal SYNCAL_FIRST_ERROR.json --out METRICS.json"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--mc', required=True); ap.add_argument('--prm', required=True)
ap.add_argument('--syncal', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
ref = {u: r['first_error'] for u, r in json.load(open(a.mc))['ref'].items() if r['status'] == 'ok'}
prm = {u: r['first_error'] for u, r in json.load(open(a.prm)).items()}
syn = {u: int(v) for u, v in json.load(open(a.syncal)).items()}
U = sorted(u for u in ref if u in prm and u in syn)
missing = dict(no_prm=sum(u not in prm for u in ref), no_syncal=sum(u not in syn for u in ref))
R = np.array([ref[u] for u in U])
def per(pred):
    p = np.array([pred[u] for u in U])
    m1 = (p == R).astype(float)
    m2 = ((p == -1) | (p <= R)).astype(float)
    pp = np.where(p == -1, 0, p)
    m3 = np.where(R > 0, np.minimum(pp, R) / np.maximum(R, 1), np.nan)
    m4 = (p == -1).astype(float)
    return dict(M1=m1, M2=m2, M3=m3, M4=m4)
PA, PB = per(prm), per(syn)
qid = np.array([u.rsplit('_r', 1)[0] for u in U]); Q = np.unique(qid)
idx = {q: np.where(qid == q)[0] for q in Q}
rng = np.random.default_rng(a.seed)
def mean(x, ii=None):
    x = x if ii is None else x[ii]
    return float(np.nanmean(x)) * 100
out = dict(n=len(U), n_questions=len(Q), missing=missing, A_prm08={}, B_syncal={}, B_minus_A={})
for k in ('M1', 'M2', 'M3', 'M4'):
    out['A_prm08'][k] = mean(PA[k]); out['B_syncal'][k] = mean(PB[k])
    d = []
    for _ in range(a.boot):
        ii = np.concatenate([idx[q] for q in rng.choice(Q, len(Q))])
        d.append(mean(PB[k], ii) - mean(PA[k], ii))
    out['B_minus_A'][k] = dict(point=out['B_syncal'][k] - out['A_prm08'][k],
                              ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
out['go'] = dict(rule='B.M2 >= A.M2 - 5 and B.M3 >= 0.8 * A.M3',
                 m2_ok=out['B_syncal']['M2'] >= out['A_prm08']['M2'] - 5,
                 m3_ok=out['B_syncal']['M3'] >= 0.8 * out['A_prm08']['M3'])
out['go']['pass'] = bool(out['go']['m2_ok'] and out['go']['m3_ok'])
json.dump(out, open(a.out, 'x'), indent=1)
print(json.dumps({k: out[k] for k in ('n', 'A_prm08', 'B_syncal', 'go')}, indent=1))
