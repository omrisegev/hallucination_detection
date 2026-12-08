"""Re-score check (Omri 2026-12-08 17:23 UTC "לנקד מחדש"): rebuild the scorer inputs of the TRAINING targets exactly as
p2_hook.apply_p2 did (rollouts.jsonl + answers_C.json from the saved per-step records: uid, problem, truncated text,
steps = split_steps(text, prefilled_step1=True)), for training steps LO..HI (latest attempt t0 per step), so that
score_batch.sh can score them with a FIXED model (the step-40 policy). Also writes TRAIN_FLAGS.json: the flags training
recorded for those rows (scored by the step-n policy at the time). Reads no label.
python rescore_build.py RUN_DIR LO HI OUT_DIR"""
import gzip, glob, hashlib, json, os, re, sys
sys.path.insert(0, '/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/code_vppo_v1/results/vppo_first_error_v1')
from vppo_common import split_steps
run, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
os.makedirs(out); best = {}
for f in glob.glob(os.path.join(run, 'steps', 'step_*.jsonl.gz')):
    m = re.match(r'step_(\d+)_\d+_(\d+)', os.path.basename(f)); s, t = int(m[1]), int(m[2])
    if lo <= s <= hi and (s not in best or t > best[s][0]):
        best[s] = (t, f)
rows, answers, train = [], [], {}
for s in sorted(best):
    for l in gzip.open(best[s][1], 'rt'):
        r = json.loads(l)
        if r['mode'] == 'fallback_unparsed':
            continue
        steps = split_steps(r['text'], prefilled_step1=True)
        assert steps is not None and len(steps) == r['steps'], (r['uid'], r['steps'])
        qid = hashlib.sha1(r['problem'].encode()).hexdigest()[:12]
        rows.append(dict(uid=r['uid'], qid=qid, k=r['row'], problem=r['problem'], response=r['text'], steps=steps))
        answers.append(dict(uid=r['uid'], question=r['problem'], steps=steps, group=qid))
        train[r['uid']] = dict(step=s, flagged=r.get('flagged', []), mode=r['mode'])
with open(os.path.join(out, 'rollouts.jsonl'), 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
json.dump(answers, open(os.path.join(out, 'answers_C.json'), 'w'))
json.dump(dict(steps=sorted(best), files=[best[s][1] for s in sorted(best)], rows=train), open(os.path.join(out, 'TRAIN_FLAGS.json'), 'w'))
print('REBUILT', run, lo, hi, len(answers), 'rows from', len(best), 'steps')
