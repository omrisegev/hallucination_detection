from common import *
import transforms as T
from fused import compare
D = load_all()
NONDIG = list(range(13))
for bench in ('processbench', 'prmbench'):
    P, e = D[bench, 'C', 'dev']; B = T.base(P); raw = SD.readout(P)
    k1 = {f: T.pos_center(B[f], P) for f in ('cs', 'rz', 'rd')}
    arms = {'base': {}, 'K1_pos3': k1, 'K2_pos_cs_rd': {f: k1[f] for f in ('cs', 'rd')},
            'K3_pos3_le2': {f: T.pos_center(B[f], P, maxpos=2) for f in ('cs', 'rz', 'rd')},
            'K5_pos3_rdres': dict(k1, rd=T.resid_on(k1['rd'], k1['cs'], P)[0])}
    out = compare(P, arms)
    # K4: position-center the 13 non-digit channels (extension beyond the three features)
    bt = S.Boot(P.group); raw4 = raw.copy()
    for j in NONDIG: raw4[:, j] = T.pos_center(raw[:, j], P)
    ev, s, f, X = S.step_eval(P, raw4); r4 = RA.score_flags(P, f, bt.W, bt.gi)
    ev0, s0, f0, _ = S.step_eval(P, raw); r0 = RA.score_flags(P, f0, bt.W, bt.gi)
    m = 'PRMScore' if bench == 'prmbench' else 'SLA'; d = r4['_boot'][m] - r0['_boot'][m]
    for nm, r in out.items():
        print(bench, f'{nm:16s}', round(r[m], 2), round(r['d'], 2), [round(x, 2) for x in r['ci']], round(r['fused_wauc'], 4))
    print(bench, 'K4_pos13        ', round(r4['_boot'][m][0], 2), round(d[0], 2), [round(np.quantile(d[1:], q), 2) for q in (.025, .975)], round(within_auc(s, P.off, first_wrong(P)), 4))
    if bench == 'processbench':
        for nm, cols in (('base', {}), ('K1', k1)):
            r = SD.readout(P)
            for c, x in cols.items(): r[:, {'cs': CS, 'rz': RZ, 'rd': RD}[c]] = x
            _, s, f, _ = S.step_eval(P, r); pred = L.pb_predict(f, P.off); er = P.lab >= 0
            print('  PB', nm, 'err answers: pred<gold %.1f  ==gold %.1f  >gold %.1f | pred at step0 %.1f' % tuple(100 * np.array([np.mean(pred[er] < P.lab[er]), np.mean(pred[er] == P.lab[er]), np.mean(pred[er] > P.lab[er]), np.mean(pred[er] == 0)])))
