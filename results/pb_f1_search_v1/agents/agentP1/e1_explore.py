"""LABEL-FREE exploration 1: synthetic exact hit of k for a family of location readouts (Rule C open set kept).
Also real-dev unlabeled exposure (share of opened answers whose report changes). No gold label is read."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentP1')
import p1_lib as P1

t0 = time.time()


def family(bench, tau, refv, beta, g0):
    """(label, readout name, params). thr(b) = (1 - b) quantile of Rule C's reference; b = beta -> tau."""
    R = [('C0', 'C0', {}), ('F0', 'F0', {}), ('MK', 'MK', {}), ('MA', 'MA', {}), ('MS', 'MS', {}), ('RMK', 'RMK', {}),
         ('JK', 'JK', {'g0': g0}), ('JKs', 'JKs', {}), ('CPg', 'CPg', {}), ('CPs', 'CPs', {}), ('CPgK', 'CPgK', {}),
         ('CPsK', 'CPsK', {}), ('CPgX', 'CPgX', {})]
    for b in (.6, .7, .8, .9, 1.0):
        R.append((f'FG{b:.2f}', 'FG', {'thr': P1.thr_of(refv, b)}))
    for b in (beta, .6, .7, .8):
        R.append((f'XG{b:.2f}', 'XG', {'thr': P1.thr_of(refv, b)}))
    for b in (beta, .6, .7, .8, .9):
        R.append((f'BO{b:.2f}', 'BO', {'thr': P1.thr_of(refv, b)}))
        R.append((f'RO{b:.2f}', 'RO', {'thr': P1.thr_of(refv, b)}))
    for c in (0., .5, 1.):
        R.append((f'BOS{c:.1f}', 'BOS', {'c': c}))
    for c in (0., .5, 1., 1.5):
        R.append((f'JE{c:.1f}', 'JE', {'c': c, 'g0': g0}))
        R.append((f'JEs{c:.1f}', 'JEs', {'c': c}))
    return R


OUT = {}
for bench in ('processbench', 'prmbench'):
    U = P1.setup(bench)
    B, Cd, tau, refv = U['B'], U['Cd'], U['tau'], U['refv']
    s0, f0, sg = B['s0'], B['f0'], B['sgC']; g0 = float(sg.mean())
    fam = family(bench, tau, refv, P1.BETA_C[bench], g0)
    openR = P1.open_mask(f0, sg, Cd.off, tau)
    # parents' quantities (real answers)
    firstF = L_first = np.array([np.flatnonzero(f0[a:b])[0] for a, b in zip(Cd.off[:-1], Cd.off[1:])])
    rep_par = {lab: P1.reports(nm, s0, f0, sg, Cd.off, tau, pr) for lab, nm, pr in fam}
    c0_par = rep_par['C0']
    res = dict(tau=tau, real_open_share=float(openR.mean()), n_real=int(Cd.n))
    # real exposure
    res['real_exposure'] = {lab: dict(changed_share_of_open=float(np.mean(r[openR] != c0_par[openR])),
                                      earlier=float(np.mean(r[openR] < c0_par[openR])), later=float(np.mean(r[openR] > c0_par[openR])),
                                      mean_rel_pos=float(np.mean(r[openR] / np.maximum(np.diff(Cd.off)[openR] - 1, 1))))
                            for lab, r in rep_par.items()}
    syn = {}
    for V, c in U['ch'].items():
        k, pj, off = c['k'], c['pj'], c['off']
        openC = P1.open_mask(c['f'], c['g'], off, tau)
        filt = {'none': np.ones(len(k), bool), 'gap_ge_k': firstF[pj] >= k,
                'surv_ge_k': (c0_par[pj] >= k) | (c0_par[pj] < 0), 'par_closed': c0_par[pj] < 0}
        rep_ch = {lab: P1.reports(nm, c['s'], c['f'], c['g'], off, tau, pr) for lab, nm, pr in fam}
        d = dict(n=int(len(k)), child_open=float(openC.mean()), filt_n={a: int(m.sum()) for a, m in filt.items()},
                 filt_child_open={a: float(openC[m].mean()) for a, m in filt.items()})
        tab = {}
        for lab, r in rep_ch.items():
            rp = rep_par[lab][pj]
            row = {}
            for a, m in filt.items():
                mo = m & openC
                row[a] = dict(hit=float(np.mean(r[mo] == k[mo])), early=float(np.mean(r[mo] < k[mo])), late=float(np.mean(r[mo] > k[mo])),
                              dhit=float(np.mean(r[m] == k[m]) - np.mean(rp[m] == k[m])))
            tab[lab] = row
        d['table'] = tab
        syn[V] = d
    res['syn'] = syn
    OUT[bench] = res
    # print compact
    print(f'== {bench}  tau {tau:.4f}  real open {openR.mean():.3f}  ({time.time() - t0:.1f}s)')
    for V in ('V3', 'V4'):
        d = syn[V]; print(f'  {V} n {d["n"]} child_open {d["child_open"]:.3f} filt_n {d["filt_n"]} filt_open', {a: round(v, 3) for a, v in d['filt_child_open'].items()})
    hdr = f'{"readout":10s} {"chg":>5s} {"earl":>5s} | ' + ' | '.join(f'{V}:{a[:8]:8s}' for V in ('V3', 'V4') for a in ('none', 'gap_ge_k', 'surv_ge_k', 'par_clos'))
    print(hdr)
    for lab, _, _ in fam:
        ex = res['real_exposure'][lab]
        cells = []
        for V in ('V3', 'V4'):
            for a in ('none', 'gap_ge_k', 'surv_ge_k', 'par_closed'):
                x = syn[V]['table'][lab][a]; cells.append(f'{100 * x["hit"]:5.1f}/{100 * x["dhit"]:5.1f}')
        print(f'{lab:10s} {100 * ex["changed_share_of_open"]:5.1f} {100 * ex["earlier"]:5.1f} | ' + ' | '.join(cells))

json.dump(P1.RA.rnd(OUT, 5), open(f'{WS}/agentP1/out/E1_EXPLORE.json', 'w'), indent=1)
print('seconds', round(time.time() - t0, 1))
