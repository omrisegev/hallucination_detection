"""LABEL-FREE exploration 3: guarded prefix change points and combinations; prints d_hit and d_dhit per cell,
and the synthetic change rate (children) next to the real change rate. No gold label."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentP1')
import p1_lib as P1
t0 = time.time(); FILTS = ('none', 'gap_ge_k', 'surv_ge_k', 'par_closed')


def fam3(refv, beta, tau):
    R = [('C0', 1, 'C0', {}), ('CPgG', 2, 'CPgG', {'thr': tau}), ('CPsG', 2, 'CPsG', {'thr': tau}), ('CPsP', 2, 'CPsP', {}),
         ('CPgP', 2, 'CPgP', {}), ('BOSGt', 2, 'BOSG', {'c': 0., 'thr': tau})]
    for b in (beta, .6, .7):
        R.append((f'CPsPG{b:.2f}', 3, 'CPsPG', {'thr': P1.thr_of(refv, b)}))
        R.append((f'CPgPG{b:.2f}', 3, 'CPgPG', {'thr': P1.thr_of(refv, b)}))
    R += [('CPgGF', 3, 'CPgGF', {'thr': tau}), ('CPsGF', 3, 'CPsGF', {'thr': tau}), ('CPmG', 3, 'CPmG', {'thr': tau}),
          ('CPgGR', 3, 'CPgGR', {'thr': tau}), ('CPgGJ', 3, 'CPgGJ', {'thr': tau})]
    return R


def rep(kind, nm, s, f, g, off, tau, pr):
    return {1: P1.reports, 2: P1.reports2, 3: P1.reports3}[kind](nm, s, f, g, off, tau, pr)


OUT = {}
for bench in ('processbench', 'prmbench'):
    U = P1.setup(bench); B, Cd, tau, refv = U['B'], U['Cd'], U['tau'], U['refv']
    s0, f0, sg = B['s0'], B['f0'], B['sgC']; fam = fam3(refv, P1.BETA_C[bench], tau)
    openR = P1.open_mask(f0, sg, Cd.off, tau)
    firstF = np.array([np.flatnonzero(f0[a:b])[0] for a, b in zip(Cd.off[:-1], Cd.off[1:])])
    rp = {lab: rep(kd, nm, s0, f0, sg, Cd.off, tau, pr) for lab, kd, nm, pr in fam}; c0p = rp['C0']
    res = {lab: dict(real_changed=float(np.mean(rp[lab][openR] != c0p[openR])), syn_changed={}, cells={}) for lab, *_ in fam}
    for V, c in U['ch'].items():
        k, pj, off = c['k'], c['pj'], c['off']; openC = P1.open_mask(c['f'], c['g'], off, tau)
        filt = {'none': np.ones(len(k), bool), 'gap_ge_k': firstF[pj] >= k, 'surv_ge_k': (c0p[pj] >= k) | (c0p[pj] < 0), 'par_closed': c0p[pj] < 0}
        rc0 = rep(1, 'C0', c['s'], c['f'], c['g'], off, tau, {})
        for lab, kd, nm, pr in fam:
            r = rep(kd, nm, c['s'], c['f'], c['g'], off, tau, pr); rpp = rp[lab][pj]
            res[lab]['syn_changed'][V] = float(np.mean(r[openC] != rc0[openC]))
            for a, m in filt.items():
                mo = m & openC
                h = float(np.mean(r[mo] == k[mo])); h0 = float(np.mean(rc0[mo] == k[mo]))
                dh = float(np.mean(r[m] == k[m]) - np.mean(rpp[m] == k[m])); dh0 = float(np.mean(rc0[m] == k[m]) - np.mean(c0p[pj][m] == k[m]))
                res[lab]['cells'][f'{V}:{a}'] = dict(hit=h, d_hit=h - h0, d_dhit=dh - dh0, gain=int(np.sum((r[mo] == k[mo]) & (rc0[mo] != k[mo]))),
                                                     loss=int(np.sum((r[mo] != k[mo]) & (rc0[mo] == k[mo]))), n_open=int(mo.sum()))
    OUT[bench] = res
    print(f'== {bench} ({time.time() - t0:.1f}s)  d_hit / d_dhit (pts) per cell; mean,min of d_hit over 6 filtered cells')
    for lab, *_ in fam:
        cl = res[lab]['cells']; fc = [cl[f'{V}:{a}']['d_hit'] for V in ('V3', 'V4') for a in FILTS[1:]]
        cells = ' '.join(f'{100 * cl[f"{V}:{a}"]["d_hit"]:+5.1f}/{100 * cl[f"{V}:{a}"]["d_dhit"]:+5.1f}' for V in ('V3', 'V4') for a in FILTS)
        sc = res[lab]['syn_changed']
        print(f'{lab:10s} real {100 * res[lab]["real_changed"]:4.1f} syn {100 * sc["V3"]:4.1f}/{100 * sc["V4"]:4.1f} | {cells} | {100 * np.mean(fc):+5.2f} {100 * np.min(fc):+5.1f}')
json.dump(P1.RA.rnd(OUT, 5), open(f'{WS}/agentP1/out/E3_EXPLORE.json', 'w'), indent=1)
print('seconds', round(time.time() - t0, 1))
