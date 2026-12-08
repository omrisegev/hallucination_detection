"""Re-score check: for each RUN and window, noflag share of the training targets as recorded in training (scored by the
step-n policy) versus re-scored offline by the step-40 policy with the same scorer; per-answer flag agreement.
python rescore_compare.py B RUN [RUN ...]"""
import json, os, sys
B = sys.argv[1]; out = {}
for R in sys.argv[2:]:
    for W in ('31-40', '41-50'):
        D = f'{B}/recal40/{R}/rescore_train_{W}'
        if not os.path.exists(f'{D}/FLAGS.json'):
            continue
        tr = json.load(open(f'{D}/TRAIN_FLAGS.json'))['rows']
        off = {u: a['flagged'] for u, a in json.load(open(f'{D}/FLAGS.json'))['answers'].items()}
        assert set(tr) == set(off)
        n = len(tr)
        out[f'{R} {W}'] = dict(n=n, noflag_train=sum(not tr[u]['flagged'] for u in tr) / n,
                               noflag_offline_step40=sum(not off[u] for u in tr) / n,
                               same_flags=sum(sorted(tr[u]['flagged']) == sorted(off[u]) for u in tr) / n,
                               same_noflag_status=sum((not tr[u]['flagged']) == (not off[u]) for u in tr) / n)
print(json.dumps(out, indent=1))
