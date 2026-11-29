from common import *
import transforms as T
D = load_all()
CELLS = [(b, v) for b in ('processbench', 'prmbench') for v in ('V6', 'V7', 'V8', 'C')]
res = {}
for b, v in CELLS:
    P, e = D[b, v, 'dev']; B = T.base(P); H = P.hard[:, 0, 0]; VE = P.hard[:, 1, 0]; V = {}
    V['cs', 'base'] = B['cs']; V['cs', 'minusH'] = B['cs'] - H; V['cs', 'ratioH'] = B['cs'] / np.maximum(H, 1e-3)
    V['cs', 'std_by_VE'] = (B['cs'] - H) / np.sqrt(VE + .01)
    V['rz', 'base'] = B['rz']; V['rz', 'avg_rec'] = T.az(B['rz'], P.off) + T.az(T.rz_rec(P), P.off)
    V['rz', 'plus_cs'] = T.az(B['rz'], P.off) + T.az(B['cs'], P.off)
    V['rd', 'base'] = B['rd']; V['rd', 'minusH'] = T.az(B['rd'], P.off) - T.az(H, P.off)
    V['rd', 'over_cs'] = T.resid_on(B['rd'], B['cs'], P)[0]
    for k, x in V.items(): res[(b, v) + k] = feat_metrics(P, e, x)
names = list(dict.fromkeys(k[2:] for k in res))
for met in ('sauc', 'wauc'):
    print('\n==', met, ' '.join(f'{b[:4]}/{v}' for b, v in CELLS))
    for f, t in names:
        print(f'{f}:{t:12s}', ' '.join(f'{res[(b, v, f, t)][met]:.3f}' for b, v in CELLS))
