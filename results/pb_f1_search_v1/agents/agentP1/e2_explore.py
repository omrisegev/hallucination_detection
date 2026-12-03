"""LABEL-FREE exploration 2: guarded change-point / back-off readouts. Prints, per readout, the synthetic exact-hit
difference vs Rule C's location (C0) in each (bench, V, parent filter) cell, plus real-dev exposure. No gold label."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentP1')
import p1_lib as P1

t0 = time.time()
FILTS = ('none', 'gap_ge_k', 'surv_ge_k', 'par_closed')


def fam2(refv, beta):
    R = [('C0', 1, 'C0', {}), ('CPs', 1, 'CPs', {}), ('CPg', 1, 'CPg', {}), ('BOS0.5', 1, 'BOS', {'c': .5}),
         ('BOS1.0', 1, 'BOS', {'c': 1.})]
    for c in (.25, .75):
        R.append((f'BOS{c:.2f}', 1, 'BOS', {'c': c}))
    for b in (beta, .6, .7, .8):
        R.append((f'CPsG{b:.2f}', 2, 'CPsG', {'thr': P1.thr_of(refv, b)}))
        R.append((f'CPgG{b:.2f}', 2, 'CPgG', {'thr': P1.thr_of(refv, b)}))
    for c in (0., .5, 1.):
        R.append((f'CPsZ{c:.1f}', 2, 'CPsZ', {'c': c}))
        R.append((f'CPgZ{c:.1f}', 2, 'CPgZ', {'c': c}))
    for c in (.5, 1., 1.5, 2.):
        R.append((f'CPsW{c:.1f}', 2, 'CPsW', {'c': c}))
    R += [('CPsP', 2, 'CPsP', {}), ('CPgP', 2, 'CPgP', {}), ('EPs', 2, 'EPs', {}), ('EPg', 2, 'EPg', {}),
          ('EPsX', 2, 'EPsX', {}), ('EPgX', 2, 'EPgX', {}), ('BOSF', 2, 'BOSF', {})]
    for c in (0., .5):
        R.append((f'BOS1_{c:.1f}', 2, 'BOS1', {'c': c}))
    for c, b in ((0., beta), (0., .7), (.5, .7)):
        R.append((f'BOSG{c:.1f}_{b:.2f}', 2, 'BOSG', {'c': c, 'thr': P1.thr_of(refv, b)}))
    for d in (.5, 1., 1.5):
        R.append((f'BOR{d:.1f}', 2, 'BOR', {'d': d}))
    return R


def rep(kind, nm, s, f, g, off, tau, pr):
    return P1.reports(nm, s, f, g, off, tau, pr) if kind == 1 else P1.reports2(nm, s, f, g, off, tau, pr)


OUT = {}; ALL = {}
for bench in ('processbench', 'prmbench'):
    U = P1.setup(bench)
    B, Cd, tau, refv = U['B'], U['Cd'], U['tau'], U['refv']
    s0, f0, sg = B['s0'], B['f0'], B['sgC']
    fam = fam2(refv, P1.BETA_C[bench])
    openR = P1.open_mask(f0, sg, Cd.off, tau)
    firstF = np.array([np.flatnonzero(f0[a:b])[0] for a, b in zip(Cd.off[:-1], Cd.off[1:])])
    rp = {lab: rep(kd, nm, s0, f0, sg, Cd.off, tau, pr) for lab, kd, nm, pr in fam}
    c0p = rp['C0']
    res = {}
    for lab, kd, nm, pr in fam:
        r = rp[lab]
        res[lab] = dict(real_changed=float(np.mean(r[openR] != c0p[openR])), real_earlier=float(np.mean(r[openR] < c0p[openR])), cells={})
    for V, c in U['ch'].items():
        k, pj, off = c['k'], c['pj'], c['off']
        openC = P1.open_mask(c['f'], c['g'], off, tau)
        filt = {'none': np.ones(len(k), bool), 'gap_ge_k': firstF[pj] >= k,
                'surv_ge_k': (c0p[pj] >= k) | (c0p[pj] < 0), 'par_closed': c0p[pj] < 0}
        rc0 = rep(1, 'C0', c['s'], c['f'], c['g'], off, tau, {})
        for lab, kd, nm, pr in fam:
            r = rep(kd, nm, c['s'], c['f'], c['g'], off, tau, pr); rpp = rp[lab][pj]
            for a, m in filt.items():
                mo = m & openC
                h = float(np.mean(r[mo] == k[mo])); h0 = float(np.mean(rc0[mo] == k[mo]))
                dh = float(np.mean(r[m] == k[m]) - np.mean(rpp[m] == k[m])); dh0 = float(np.mean(rc0[m] == k[m]) - np.mean(c0p[pj][m] == k[m]))
                # paired counts of gains / losses vs C0 among opened filtered children
                gain = int(np.sum((r[mo] == k[mo]) & (rc0[mo] != k[mo]))); loss = int(np.sum((r[mo] != k[mo]) & (rc0[mo] == k[mo])))
                res[lab]['cells'][f'{V}:{a}'] = dict(hit=h, d_hit=h - h0, d_dhit=dh - dh0, gain=gain, loss=loss, n_open=int(mo.sum()))
    OUT[bench] = res
    print(f'== {bench} tau {tau:.4f} ({time.time() - t0:.1f}s)   cells: d_hit (pts) [gain/loss] ; filtered mean / min over 6 filtered cells')
    for lab, *_ in fam:
        cl = res[lab]['cells']
        fc = [cl[f'{V}:{a}']['d_hit'] for V in ('V3', 'V4') for a in FILTS[1:]]
        cells = ' '.join(f'{100 * cl[f"{V}:{a}"]["d_hit"]:+5.1f}[{cl[f"{V}:{a}"]["gain"]}/{cl[f"{V}:{a}"]["loss"]}]' for V in ('V3', 'V4') for a in FILTS)
        print(f'{lab:13s} chg {100 * res[lab]["real_changed"]:4.1f} | {cells} | mean {100 * np.mean(fc):+5.2f} min {100 * np.min(fc):+5.1f}')
json.dump(P1.RA.rnd(OUT, 5), open(f'{WS}/agentP1/out/E2_EXPLORE.json', 'w'), indent=1)
print('seconds', round(time.time() - t0, 1))
