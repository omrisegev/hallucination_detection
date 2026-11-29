from common import *
import transforms as T
from fused import compare
D = load_all()
for bench in ('processbench', 'prmbench'):
    P, e = D[bench, 'C', 'dev']; B = T.base(P)
    avg = T.az(B['rz'], P.off) + T.az(T.rz_rec(P), P.off)
    k2 = {f: T.pos_center(B[f], P) for f in ('cs', 'rd')}
    arms = {'base': {}, 'K2': k2, 'rz_avgrec': {'rz': avg}, 'K6_K2+avgrec': dict(k2, rz=avg),
            'K7_pos3_avgrec': dict(k2, rz=T.pos_center(avg, P))}
    out = compare(P, arms); m = 'PRMScore' if bench == 'prmbench' else 'SLA'
    fw = first_wrong(P)
    for nm, r in out.items(): print(bench, f'{nm:16s}', round(r[m], 2), round(r['d'], 2), [round(x, 2) for x in r['ci']], round(r['fused_wauc'], 4))
    print('  (b) rz avg pos', round(within_auc(T.pos_center(avg, P), P.off, fw), 3), '(a)', round(feat_metrics(P, e, T.pos_center(avg, P))['sauc'], 3))
