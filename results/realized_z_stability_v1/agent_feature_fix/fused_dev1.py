from common import *
import transforms as T
from fused import compare
D = load_all()
for bench in ('processbench', 'prmbench'):
    P, e = D[bench, 'C', 'dev']; B = T.base(P)
    arms = {'base': {}}
    for f in ('cs', 'rz', 'rd'):
        arms[f + '_posmed'] = {f: T.pos_center(B[f], P)}
        arms[f + '_posmed_le2'] = {f: T.pos_center(B[f], P, maxpos=2)}
    arms['all3_posmed'] = {f: T.pos_center(B[f], P) for f in ('cs', 'rz', 'rd')}
    arms['all3_posmed_le2'] = {f: T.pos_center(B[f], P, maxpos=2) for f in ('cs', 'rz', 'rd')}
    arms['all3_posraw'] = {f: T.pos_center_raw(B[f], P) for f in ('cs', 'rz', 'rd')}
    arms['rz_rec'] = {'rz': T.rz_rec(P)}
    for f in ('cs', 'rd'): arms[f + '_residH'] = {f: T.resid_on(B[f], P.hard[:, 0, 0], P)[0]}
    out = compare(P, arms)
    for nm, r in out.items():
        m = 'PRMScore' if bench == 'prmbench' else 'SLA'
        print(bench, f'{nm:16s}', round(r[m], 2), round(r['d'], 2), [round(x, 2) for x in r['ci']], round(r['fused_wauc'], 4), 'w(cs,rz,rd)', [round(r['W'][j], 3) for j in (2, 11, 12)])
