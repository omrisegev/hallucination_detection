"""Stage A arm A (GPU): Qwen2.5-Math-PRM-7B step scores for every parsed rollout (no label read),
then VPPO's first-error rule: first step with score < 0.8 (paper Sec. 4; threshold from the paper).
Uses the repo's model-card scorer spectral_utils.prm_scorer (one forward pass per answer).
Checkpoint/resume: atomic save every --every rows.
python prm_score.py --answers $W/rollouts/answers.json --out $W/prm/PRM_SCORES.json"""
import argparse, json, os, signal, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from spectral_utils.prm_scorer import PRM_MODEL_ID, load_prm_model, score_steps, localize_first_error

ap = argparse.ArgumentParser()
ap.add_argument('--answers', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--threshold', type=float, default=0.8); ap.add_argument('--every', type=int, default=50)
a = ap.parse_args()
STOP = {'f': False}
signal.signal(signal.SIGTERM, lambda *_: STOP.update(f=True))
A = json.load(open(a.answers))
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
def save():
    tmp = a.out + '.tmp'; json.dump(res, open(tmp, 'w')); os.replace(tmp, a.out)
mdl, tok = load_prm_model(PRM_MODEL_ID)
for i, r in enumerate(A):
    if r['uid'] in res:
        continue
    if STOP['f']:
        save(); print('SIGTERM, saved', len(res)); sys.exit(85)
    rw = [float(x) for x in score_steps(mdl, tok, r['question'], r['steps'])]
    res[r['uid']] = dict(rewards=rw, first_error=localize_first_error(rw, a.threshold))
    if len(res) % a.every == 0:
        save(); print('done', len(res), '/', len(A), flush=True)
save()
assert len(res) == len(A)
print('PRM DONE', len(res), 'threshold', a.threshold)
