import sys, numpy as np
sys.path.insert(0, '.')
import rr_common as C
for prm in C.M.PRMS:
    cell = C.Cell(prm)
    lg = cell.logit
    Xg = np.column_stack([(lg - lg.mean()) / lg.std(), cell.G16])           # no within-answer normalization at all
    s, g, d = C.lsml(Xg, Xg[:, 0])
    res = C.q_curve(cell, Xg, s, g, {})
    Xr, ab = C.build_R1(cell); s1, g1, _ = C.lsml(Xr, Xr[:, 0])
    print(prm, 'global-only groups', np.bincount(g).tolist(), 'q-curve', [(q, round(v, 3)) for q, v in res],
          'rank1 resid', round(C.rank1_offblock(Xg, g), 3))
