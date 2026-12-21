"""Descriptive (post NO-GO, coordinator request 2026-12-21): where argmax-J lands relative to the first error, on PB dev
wrong answers. J only on candidate steps (as in stage 2). Ties -> earliest. Lag = argmaxJ - first_error."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import stage2 as S
summ = json.load(open(sys.argv[1])); out = Path(sys.argv[2])
rows = {json.loads(l)['uid']: json.loads(l) for l in open(S.HERE.parent / 'stage0/gen_input_pbdev.jsonl', encoding='utf-8')}
per = S.label_free(summ, rows, np.load(S.HERE.parent / 'stage0/G_syncal_pbdev.npz'))
gold = {g['uid']: g for g in json.load(open(S.GOLD))}
res = {}
for name, key in (('J', 'J'), ('G', 'G')):
    lags, sub = [], []
    for u, d in per.items():
        gl = gold[u]; fe = next((k for k in range(d['m']) if gl['include'][k] and not gl['correct'][k]), -1)
        ok = [x for x in d['items'] if x['ok']]
        if fe < 0 or not ok:
            continue
        lags.append(min(ok, key=lambda x: (-x[key], x['c']))['c'] - fe); sub.append(d['subset'])
    lags = np.array(lags); sub = np.array(sub)
    def summ_(l):
        return dict(n=int(len(l)), before=float((l < 0).mean()), exact=float((l == 0).mean()), after=float((l > 0).mean()),
                    lag_m3_or_less=float((l <= -3).mean()), lag_m2=float((l == -2).mean()), lag_m1=float((l == -1).mean()),
                    lag_p1=float((l == 1).mean()), lag_p2=float((l == 2).mean()), lag_p3_or_more=float((l >= 3).mean()),
                    median_lag=float(np.median(l)))
    res[name] = dict(all=summ_(lags), by_subset={s: summ_(lags[sub == s]) for s in sorted(set(sub))})
json.dump(res, open(out, 'w'), indent=1)
for k, v in res.items():
    print(k, {a: round(b, 3) for a, b in v['all'].items()})
