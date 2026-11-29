"""Screen transforms on DEV only (synthetic V6-V8 dev + real C dev): metrics (a) stratified AUC, (b) within-answer AUC."""
from common import *
import transforms as T
D = load_all()
CELLS = [(b, v) for b in ('processbench', 'prmbench') for v in ('V6', 'V7', 'V8', 'C')]


def variants(P):
    B = T.base(P); out = {}
    for f in ('cs', 'rz', 'rd'):
        x = B[f]; out[f, 'base'] = x
        out[f, 'pos_med'] = T.pos_center(x, P)
        out[f, 'pos_med_le2'] = T.pos_center(x, P, maxpos=2)
        out[f, 'pos_med_scale'] = T.pos_center(x, P, scale=True)
        out[f, 'pos_mean'] = T.pos_center(x, P, stat='mean')
        out[f, 'relpos_med'] = T.relpos_center(x, P)
        out[f, 'poslen_med'] = T.pos_len_center(x, P)
        out[f, 'onset'] = T.onset(x, P)
    out['rz', 'rec'] = T.rz_rec(P); out['rz', 'rec_cent'] = T.rz_rec(P, center=True); out['rz', 'rec_tok'] = T.rz_rec(P, per_token=True)
    out['rz', 'rec_cent_pos'] = T.pos_center(T.rz_rec(P, center=True), P)
    return out


res = {}
for b, v in CELLS:
    P, e = D[b, v, 'dev']; V = variants(P)
    for k, x in V.items():
        res[(b, v) + k] = feat_metrics(P, e, x)
names = sorted({k[2:] for k in res}, key=lambda t: (t[0], t[1] != 'base', t[1]))
hdr = ' '.join(f'{b[:4]}/{v}' for b, v in CELLS)
for met in ('sauc', 'wauc'):
    print('\n==', met, '|', hdr, '| synmean realmean')
    for f, t in names:
        row = [res[(b, v, f, t)][met] for b, v in CELLS]
        syn = np.mean([r for (bb, vv), r in zip(CELLS, row) if vv in ('V7', 'V8')]); real = np.mean([row[3], row[7]])
        print(f'{f}:{t:14s}', ' '.join(f'{r:.3f}' for r in row), f'| {syn:.3f} {real:.3f}')
json.dump({'|'.join(k): v for k, v in res.items()}, open(HERE / 'SCREEN_DEV.json', 'w'), indent=0)
