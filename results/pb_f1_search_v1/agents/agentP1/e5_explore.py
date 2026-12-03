"""LABEL-FREE exploration 5: flag-set consequences (added flags) of the candidate readouts, on real dev (counts only)
and on synthetic children (where the added flag lands relative to k). No gold label."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentP1')
import p1_lib as P1
t0 = time.time()
for bench in ('processbench', 'prmbench'):
    U = P1.setup(bench); B, Cd, tau = U['B'], U['Cd'], U['tau']
    s0, f0, sg = B['s0'], B['f0'], B['sgC']; fK = f0 & (sg > tau)
    def cands(s, f, g, off):
        c0 = P1.reports('C0', s, f, g, off, tau); a = P1.reports2('CPgG', s, f, g, off, tau, {'thr': tau}); b = P1.reports2('CPsP', s, f, g, off, tau)
        return {'C0': c0, 'CPgG': a, 'CPsP': b, 'MIN': np.where(c0 >= 0, np.minimum(a, b), -1)}
    rr = cands(s0, f0, sg, Cd.off)
    print(f'== {bench}: steps {Cd.off[-1]}, f0 flags {f0.sum()}, Rule C flags {fK.sum()}')
    for lab, r in rr.items():
        fl = P1.flags_from_report(fK, Cd.off, r)
        assert np.array_equal(P1.L.pb_predict(fl, Cd.off), r)
        print(f'  {lab:5s} flags {fl.sum():6d} (added {int((fl & ~fK).sum()):5d}, removed {int((fK & ~fl).sum())}) open {np.mean(r >= 0):.3f} mean back-off {np.mean((rr["C0"] - r)[r >= 0]):.3f}')
    firstF = np.array([np.flatnonzero(f0[a:b])[0] for a, b in zip(Cd.off[:-1], Cd.off[1:])]); c0p = rr['C0']
    for V, c in U['ch'].items():
        k, pj, off = c['k'], c['pj'], c['off']; rc = cands(c['s'], c['f'], c['g'], off); c0 = rc['C0']
        m = (firstF[pj] >= k) & (c0 >= 0)
        for lab in ('CPgG', 'CPsP', 'MIN'):
            r = rc[lab]; ch = m & (r < c0)
            print(f'  {V} gap_ge_k {lab:5s}: changed {ch.sum():4d}; added flag at r<k {np.mean(r[ch] < k[ch]):.3f}  r==k {np.mean(r[ch] == k[ch]):.3f}  r>k {np.mean(r[ch] > k[ch]):.3f};  C0 of these: <k {np.mean(c0[ch] < k[ch]):.3f} ==k {np.mean(c0[ch] == k[ch]):.3f} >k {np.mean(c0[ch] > k[ch]):.3f}')
print('seconds', round(time.time() - t0, 1))
