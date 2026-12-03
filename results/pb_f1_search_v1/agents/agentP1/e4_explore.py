"""LABEL-FREE exploration 4: for the changed synthetic children, hit of k by back-off distance (C0 - r), and a few
combinations of the two leading readouts. No gold label."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentP1')
import p1_lib as P1
t0 = time.time(); FILTS = ('none', 'gap_ge_k', 'surv_ge_k', 'par_closed')
OUT = {}
for bench in ('processbench', 'prmbench'):
    U = P1.setup(bench); B, Cd, tau = U['B'], U['Cd'], U['tau']
    s0, f0, sg = B['s0'], B['f0'], B['sgC']
    c0p = P1.reports('C0', s0, f0, sg, Cd.off, tau)
    firstF = np.array([np.flatnonzero(f0[a:b])[0] for a, b in zip(Cd.off[:-1], Cd.off[1:])])
    def combos(s, f, g, off):
        c0 = P1.reports('C0', s, f, g, off, tau); a = P1.reports2('CPgG', s, f, g, off, tau, {'thr': tau}); b = P1.reports2('CPsP', s, f, g, off, tau)
        d = {'C0': c0, 'CPgG': a, 'CPsP': b, 'MIN': np.where(c0 >= 0, np.minimum(a, b), -1),
             'AND': np.where((a == b), a, c0),                               # change only when both agree
             'CPsP1': np.where(b < c0, np.maximum(b, c0 - 1), c0),           # CPsP limited to one step back
             'CPgG1': np.where(a < c0, np.maximum(a, c0 - 1), c0)}
        return d
    rr = combos(s0, f0, sg, Cd.off); openR = c0p >= 0
    res = {lab: dict(real_changed=float(np.mean(r[openR] != c0p[openR]))) for lab, r in rr.items()}
    print(f'== {bench}: real changed share', {k: round(v['real_changed'], 3) for k, v in res.items()})
    for V, c in U['ch'].items():
        k, pj, off = c['k'], c['pj'], c['off']
        rc = combos(c['s'], c['f'], c['g'], off); c0 = rc['C0']; op = c0 >= 0
        filt = {'none': np.ones(len(k), bool), 'gap_ge_k': firstF[pj] >= k, 'surv_ge_k': (c0p[pj] >= k) | (c0p[pj] < 0), 'par_closed': c0p[pj] < 0}
        for lab in ('CPgG', 'CPsP'):
            r = rc[lab]; ch = op & (r != c0); dist = c0 - r
            line = []
            for a in ('gap_ge_k', 'surv_ge_k', 'par_closed'):
                m = filt[a] & ch
                for lo, hi in ((1, 1), (2, 2), (3, 99)):
                    mm = m & (dist >= lo) & (dist <= hi)
                    line.append(f'{a[:4]}d{lo}: n{mm.sum():4d} newhit {100 * np.mean(r[mm] == k[mm]) if mm.any() else np.nan:5.1f} oldhit {100 * np.mean(c0[mm] == k[mm]) if mm.any() else np.nan:5.1f}')
            print(f'  {V} {lab}: ' + ' | '.join(line))
        for lab in ('MIN', 'AND', 'CPsP1', 'CPgG1'):
            r = rc[lab]; cells = []
            for a, m in filt.items():
                mo = m & op; cells.append(f'{100 * (np.mean(r[mo] == k[mo]) - np.mean(c0[mo] == k[mo])):+5.1f}')
            print(f'  {V} {lab:6s} d_hit by filter {cells}')
print('seconds', round(time.time() - t0, 1))
