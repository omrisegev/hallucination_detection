"""Synthetic V6-V8 dev: fused (R0 -> L-SML) within-answer AUC of the planted step, per candidate (selection support)."""
from common import *
import transforms as T
D = load_all()


def cols_for(name, P):
    B = T.base(P); pc = lambda f: T.pos_center(B[f], P)
    avg = T.az(B['rz'], P.off) + T.az(T.rz_rec(P), P.off)
    return {'base': {}, 'K1_pos3': {f: pc(f) for f in ('cs', 'rz', 'rd')}, 'K2_pos_cs_rd': {f: pc(f) for f in ('cs', 'rd')},
            'K3_pos3_le2': {f: T.pos_center(B[f], P, maxpos=2) for f in ('cs', 'rz', 'rd')},
            'rz_avgrec': {'rz': avg}}[name]


out = {}
for name in ('base', 'K1_pos3', 'K2_pos_cs_rd', 'K3_pos3_le2', 'rz_avgrec', 'K4_pos13'):
    v = []
    for b in ('processbench', 'prmbench'):
        for V in ('V6', 'V7', 'V8'):
            P, e = D[b, V, 'dev']; raw = SD.readout(P)
            if name == 'K4_pos13':
                for j in range(13): raw[:, j] = T.pos_center(raw[:, j], P)
            else:
                for c, x in cols_for(name, P).items(): raw[:, {'cs': CS, 'rz': RZ, 'rd': RD}[c]] = x
            X = L.r0_cols(raw, P.act, P.off); s, _, _ = L.lsml_linear(X); v.append(within_auc(s, P.off, P.k))
    out[name] = v; print(f'{name:14s}', ' '.join(f'{x:.4f}' for x in v), '| mean', round(np.mean(v), 4), 'V7V8 mean', round(np.mean([v[1], v[2], v[4], v[5]]), 4))
json.dump(out, open(HERE / 'SYN_FUSED_WITHIN.json', 'w'), indent=1)
