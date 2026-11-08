"""Oct 22 fusion (stored CHAIN_N16 arm) on the same 20 held-out halves as supervised_budget_v1 (PRMBench), so the
advisor email's in-domain LR figure compares against what was sent on Oct 22. Parity: the AUTO_N16 and PRM values
per repetition equal supervised_budget_v1/BUDGET.csv. CPU, stored scores, labels only score.

  COLLECTION_DATA=/Users/osegev/Desktop/hd_collection_data python in_domain_oct22.py  -> IN_DOMAIN_OCT22.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SB = HERE.parents[1] / 'supervised_budget_v1'
sys.path.insert(0, str(SB))
import budget as B  # noqa: E402  (main() is guarded)

ROWS = [r for r in csv.DictReader(open(SB / 'BUDGET.csv')) if r['bench'] == 'prmbench']
out, maxd = {}, 0.
for prm in B.PROT['prms']:
    cell = B.S1.Cell('prmbench', prm); c = cell.c
    ga = B.problem_groups(cell); ng = ga.max() + 1
    per = []
    for rep in range(B.REPS):
        rng = np.random.default_rng(B.SEED + rep)
        test = np.isin(ga, rng.permutation(ng)[: ng // 2])
        ref = next(r for r in ROWS if r['prm'] == prm and int(r['rep']) == rep)
        for a, s in (('AUTO_N16', cell.auto), ('PRM', cell.zp)):
            p = B.point(cell, s, test)
            for m in ('gap_prmscore', 'within_auc'):
                d = abs(p[m] - float(ref[f'{a}_{m}'])); maxd = max(maxd, d); assert d < 1e-9, (prm, rep, a, m, d)
        p = B.point(cell, c.arms['CHAIN_N16'], test)
        lr = {k: [r for r in ROWS if r['prm'] == prm and int(r['rep']) == rep and r['k'] == k][0] for k in ('50', 'all')}
        per.append(dict(oct22_prmscore=p['gap_prmscore'], oct22_within=p['within_auc'],
                        lr50_prmscore=float(lr['50']['LR17_gap_prmscore']), lr50_within=float(lr['50']['LR17_within_auc']),
                        lrall_prmscore=float(lr['all']['LR17_gap_prmscore']), lrall_within=float(lr['all']['LR17_within_auc'])))
    m = {k: float(np.mean([x[k] for x in per])) for k in per[0]}
    m['lr50_beats_oct22_reps'] = int(sum(x['lr50_prmscore'] > x['oct22_prmscore'] for x in per))
    m['lrall_beats_oct22_reps'] = int(sum(x['lrall_prmscore'] > x['oct22_prmscore'] for x in per))
    out[prm] = m; print(prm, {k: round(v, 3) for k, v in m.items()})
    del cell
(HERE / 'IN_DOMAIN_OCT22.json').write_text(json.dumps(dict(prmbench=out, parity_max_diff=maxd, reps=B.REPS), indent=1))
print('parity max diff', maxd)
