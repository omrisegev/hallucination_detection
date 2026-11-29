from common import *
import transforms as T
D = load_all()
CELLS = [(b, v) for b in ('processbench', 'prmbench') for v in ('V6', 'V7', 'V8', 'C')]
res = {}
for b, v in CELLS:
    P, e = D[b, v, 'dev']; B = T.base(P); V = {}
    for f in ('cs', 'rz', 'rd'):
        V[f, 'base'] = B[f]
        for cap in (2, 4, 9, 14): V[f, f'posraw{cap}'] = T.pos_center_raw(B[f], P, cap=cap)
    V['cs', 'exceed90'] = T.exceed_count(P, 2, .9); V['cs', 'exceed80'] = T.exceed_count(P, 2, .8)
    V['cs', 'exceed90_posraw'] = T.pos_center_raw(V['cs', 'exceed90'], P)
    for k, x in V.items(): res[(b, v) + k] = feat_metrics(P, e, x)
names = list(dict.fromkeys(k[2:] for k in res))
for met in ('sauc', 'wauc'):
    print('\n==', met, ' '.join(f'{b[:4]}/{v}' for b, v in CELLS))
    for f, t in names:
        row = [res[(b, v, f, t)][met] for b, v in CELLS]
        print(f'{f}:{t:16s}', ' '.join(f'{r:.3f}' for r in row))
