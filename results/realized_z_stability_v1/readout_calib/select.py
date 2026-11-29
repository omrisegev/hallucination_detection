"""Freeze the readout choice from the synthetic cells only, then score it on the real benchmarks (CALIB.json)."""
import json, numpy as np
R = json.load(open('CALIB.json')); C = R['cands']; T = R['tok_names']
SYN = list(R['syn']); REAL = list(R['real'])
S = np.array([R['syn'][k]['auc'] for k in SYN])            # cells x 11 x cands
Rl = np.array([R['real'][k]['auc'] for k in REAL])
sign = np.sign(S.mean(0)[:, C.index('top10')] - .5)          # orientation of each channel from synthetic top10
syn_q = (S.mean(0) - .5) * sign[:, None] + .5               # oriented, mean over the 6 synthetic cells
real_q = (Rl - .5) * sign[None, :, None] + .5
glob = C[int(np.argmax(syn_q.mean(0)))]
per = [C[int(np.argmax(syn_q[c]))] for c in range(11)]
out = {'sign': sign.tolist(), 'syn_mean_by_cand': dict(zip(C, syn_q.mean(0).round(4).tolist())), 'global_choice': glob, 'per_channel_choice': dict(zip(T, per)), 'real': {}}
print('synthetic mean oriented AUC by readout (all 11 channels):', out['syn_mean_by_cand']); print('global choice:', glob)
print('per-channel choice:', out['per_channel_choice'])
print(f'\n{"channel":18s} {"choice":7s} ' + ' '.join(f'{k:>18s}' for k in REAL) + '   (top10 -> global -> per-channel)')
for c, t in enumerate(T):
    i0, ig, ip = C.index('top10'), C.index(glob), C.index(per[c])
    cells = [f'{real_q[j, c, i0]:.3f}/{real_q[j, c, ig]:.3f}/{real_q[j, c, ip]:.3f}' for j in range(len(REAL))]
    print(f'{t:18s} {per[c]:7s} ' + ' '.join(f'{x:>18s}' for x in cells))
    out['real'][t] = {k: {'top10': real_q[j, c, i0], 'global': real_q[j, c, ig], 'per_channel': real_q[j, c, ip]} for j, k in enumerate(REAL)}
for name, idx in (('top10', [C.index('top10')] * 11), ('global', [C.index(glob)] * 11), ('per_channel', [C.index(p) for p in per])):
    m = [np.mean([real_q[j, c, idx[c]] for c in range(11)]) for j in range(len(REAL))]
    print(f'mean over 11 channels, {name:12s}', ' '.join(f'{k}={v:.4f}' for k, v in zip(REAL, m)))
json.dump(out, open('SELECTION.json', 'w'), indent=1, default=float)
