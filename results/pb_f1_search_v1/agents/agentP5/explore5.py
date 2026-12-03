"""LABEL-FREE diagnostic (agentP5): is the pseudo-metric gain of the jump heads a step-0 effect?
For every head: pseudo-metric max (tau re-chosen) (a) as is, (b) with step-0 GAP flags removed for ALL heads
(level playing field), and the label-free bootstrap of (b) vs ref(b)."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
from p5lib import L, RA
from explore4 import heads
from explore3 import full_children


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        c = P.build(bench); R[bench] = {}; FC = full_children(c)
        pos_local = np.arange(c['off'][-1]) - np.repeat(c['off'][:-1], np.diff(c['off']))
        c2 = dict(c); c2['f'] = c['f'] & (pos_local > 0)
        names, sg2 = [], []
        for nm, sc in heads(c, FC):
            sgP = np.r_[sc[1], sc[2]]
            a = P.FastPseudo(c, sgP).choose(); b = P.FastPseudo(c2, sgP).choose()
            R[bench][nm] = dict(asis=dict(beta=a[0], pmax=a[2]), no_step0=dict(beta=b[0], pmax=b[2]))
            names.append(nm); sg2.append(sgP)
            print(f"{bench[:4]} {nm:24s} as-is {a[2]:6.2f} (b {a[0]:.2f})   no-step0-flags {b[2]:6.2f} (b {b[0]:.2f})", flush=True)
        M, _ = P.boot_fast(c2, sg2, 100, seed=17)
        for q, nm in enumerate(names):
            d = M[:, q] - M[:, 0]
            R[bench][nm]['no_step0_boot'] = dict(diff_mean=float(d.mean()), diff_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))])
            print(f"   boot(no-step0) {nm:24s} d {d.mean():+.2f} [{np.quantile(d, .025):+.2f}, {np.quantile(d, .975):+.2f}]", flush=True)
        print('time', round(time.time() - t0), flush=True)
    json.dump(RA.rnd(R, 5), open(f'{P.WS}/agentP5/out/EXPLORE_r5_step0.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
