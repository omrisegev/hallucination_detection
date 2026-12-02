"""Stage 4: tiny perturbations of the head-2 fit input, no resampling. DEV SIDE ONLY.

space='x2'  : Gaussian noise with sd = eps * sd(column) added to the L-SML input (the RankGauss matrix) before the
              refit; the refit weights are applied to the UNPERTURBED full-pool matrix. Isolates the L-SML rule.
space='raw' : the same noise added to the raw columns before the RankGauss reference is refitted. Several channels are
              heavily tied (dominant_freq16 has ~100 distinct values in 12,703 steps), so even tiny raw noise breaks
              ties and changes their RankGauss values materially; the size of the change is recorded.
mode 'all16' perturbs every column; 'three_non_trio' perturbs 3 random columns outside (2, 11, 12).
The head-1 score used for the sign rule is the unperturbed full-data head 1. Labels are used only to score flags.
"""
import json
import time

import numpy as np

import ps_common as P

NON_TRIO = [j for j in range(16) if j not in P.TRIO]
PLAN = {'processbench': dict(x2=((1e-4, 50), (1e-3, 50), (1e-2, 50), (3e-2, 50)), raw=((1e-3, 25), (1e-2, 25))),
        'prmbench': dict(x2=((1e-3, 25), (1e-2, 25)), raw=((1e-3, 15), (1e-2, 15)))}


def main():
    t0 = time.time()
    out = {}
    for bench, plan in PLAN.items():
        dv = P.load_dev(bench)
        k = P.G.syncal_count(bench, dv.syn, dv.off)
        rg0 = P.L.RankGauss(dv.raw, dv.act)
        x2 = rg0(dv.raw, dv.act)
        s1 = P.head1_score(dv.raw, dv.act, dv.off)
        base = P.head2_fit(x2, s1)
        sd_x2 = x2.std(0)
        sd_raw = dv.raw.std(0)
        rows = []
        for space, grid in plan.items():
            for eps, reps in grid:
                for mode in ('all16', 'three_non_trio'):
                    for r in range(reps):
                        rng = np.random.default_rng([20261202, int(round(eps * 1e6)), 0 if mode == 'all16' else 1, r,
                                                     0 if space == 'x2' else 1])
                        cols = list(range(16)) if mode == 'all16' else sorted(rng.choice(NON_TRIO, 3, replace=False).tolist())
                        if space == 'x2':
                            xp = x2.copy()
                            xp[:, cols] += eps * sd_x2[cols] * rng.standard_normal((len(xp), len(cols)))
                            apply_m = x2
                            change = None
                        else:
                            rawp = dv.raw.copy()
                            rawp[:, cols] += eps * sd_raw[cols] * rng.standard_normal((len(rawp), len(cols)))
                            rgp = P.L.RankGauss(rawp, dv.act)
                            xp = rgp(rawp, dv.act)
                            apply_m = rgp(dv.raw, dv.act)
                            cc = [float(np.corrcoef(xp[:, j], x2[:, j])[0, 1]) for j in range(16)]
                            change = dict(min_corr_x2=min(cc), col_min_corr=int(np.argmin(cc)),
                                          corr=[round(c, 6) for c in cc])
                        fit = P.head2_fit(xp, s1)
                        cur = P.curve(xp)
                        assert cur['K'] == fit.K
                        res = sorted(c['residual'] for c in cur['curve'])
                        sg = apply_m @ fit.w2
                        tau, flags, info = P.G.transfer(bench, dv.gap, sg, k, dv.off)
                        rec = dict(space=space, eps=eps, mode=mode, rep=r, cols=cols, K=fit.K, part=P.pstr(fit.part),
                                   changed=bool(fit.part != base.part), w2=[float(v) for v in fit.w2],
                                   w2_maxabs_change=float(np.abs(fit.w2 - base.w2).max()),
                                   metric=P.metric(bench, flags, dv.lab), rel_gap=(res[1] - res[0]) / res[1],
                                   x2_change=change)
                        rows.append(rec)
                    sel = [x for x in rows if x['space'] == space and x['eps'] == eps and x['mode'] == mode]
                    ms = np.array([x['metric'] for x in sel])
                    print(bench, space, eps, mode, 'changed', sum(x['changed'] for x in sel), '/', len(sel),
                          'metric min/med/max', round(ms.min(), 3), round(np.median(ms), 3), round(ms.max(), 3),
                          round(time.time() - t0, 1), 's', flush=True)
        out[bench] = dict(k=k, base_part=P.pstr(base.part), base_K=base.K, rows=rows)
    out['seconds'] = time.time() - t0
    P.save(P.OUT / 'perturb.json', out)
    print('done', round(out['seconds'], 1))


if __name__ == '__main__':
    main()
