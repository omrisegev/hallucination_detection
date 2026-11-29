"""PB / PRMB: mean answer-z of realized_z on first-error vs correct steps (before the first error / clean answers),
by step position, base vs a_pos, test side. Diagnostic of the late-step sign flip (REPORT.md of agent_feature_fix)."""
from tl_common import *
D = load(); out = {}
for bench in ('processbench', 'prmbench'):
    d = D[bench, 'test']; P, rows = d['P'], d['rows']; t = D[bench, 't']
    V = variants(t, d['tokmask'], ['a_pos'])['a_pos']['rz'][rows]; B = SD.readout(P)[:, RZ]
    fw = first_wrong(P); ans = np.repeat(np.arange(P.n), np.diff(P.off)); f = fw[ans]
    pos_m = (f >= 0) & (P.pos == f); neg_m = (f < 0) | (P.pos < f); res = {}
    for nm, x in (('base', B), ('a_pos', V)):
        z = TR.az(x, P.off); r = []
        for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 99)):
            pm = pos_m & (P.pos >= lo) & (P.pos < hi); nm_ = neg_m & (P.pos >= lo) & (P.pos < hi)
            r.append(dict(pos=f'{lo}-{hi - 1}', err=round(float(z[pm].mean()), 3), ok=round(float(z[nm_].mean()), 3), n_err=int(pm.sum())))
        res[nm] = r
    out[bench] = res; print(bench, json.dumps(res))
json.dump(out, open(HERE / 'SIGNFLIP_TEST.json', 'w'), indent=1)
