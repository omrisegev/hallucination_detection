"""Stage 3: question-group bootstrap of the ORIGINAL head 2 (no correction). DEV SIDE ONLY.

Each draw resamples dev question groups with replacement, refits the RankGauss reference AND the L-SML weights on the
resample (head 1 is refitted too, only for Phase.fit_maps' sign rule, exactly as G.fit_maps does), then applies the
refit to the FULL dev pool at SynCal's matched count (G.transfer). This is a stability diagnostic of the fit; the
scored pool contains the resampled answers, so it is NOT an out-of-sample estimate.
Labels are used only to score the flags.
"""
import json
import sys
import time

import numpy as np

import ps_common as P

DRAWS = {'processbench': 400, 'prmbench': 200}
SEED = {'processbench': 20261202, 'prmbench': 20261203}


def run(bench, draws):
    dv = P.load_dev(bench)
    k = P.G.syncal_count(bench, dv.syn, dv.off)
    x2_full = P.L.RankGauss(dv.raw, dv.act)(dv.raw, dv.act)
    rng = np.random.default_rng(SEED[bench])
    log = (P.OUT / f'bootstrap_{bench}.jsonl').open('w')
    rows_out = []
    t0 = time.time()
    for b in range(draws):
        answers, rows, off_b = P.group_bootstrap_rows(dv.group, dv.off, rng)
        raw_b, act_b = dv.raw[rows], dv.act[rows]
        rg_b = P.L.RankGauss(raw_b, act_b)
        x2_b = rg_b(raw_b, act_b)
        s1_b = P.head1_score(raw_b, act_b, off_b)
        fit = P.head2_fit(x2_b, s1_b)
        cur = P.curve(x2_b)
        assert cur['K'] == fit.K and cur['curve'][fit.K - 2]['part'] == fit.part, (cur['K'], fit.K)
        res = sorted(c['residual'] for c in cur['curve'])
        sg = rg_b(dv.raw, dv.act) @ fit.w2
        tau, flags, info = P.G.transfer(bench, dv.gap, sg, k, dv.off)
        m = P.metric(bench, flags, dv.lab)
        sg_alt = x2_full @ fit.w2                                    # same weights, full-pool RankGauss reference
        m_alt = P.metric(bench, P.G.transfer(bench, dv.gap, sg_alt, k, dv.off)[1], dv.lab)
        rec = dict(b=b, n_answers=int(len(answers)), n_unique_answers=int(len(np.unique(answers))), K=fit.K,
                   part=P.pstr(fit.part), w2=[float(v) for v in fit.w2], metric=m, metric_fullref=m_alt,
                   tie=info['tie'], achieved=info['achieved'], rel_gap=(res[1] - res[0]) / res[1],
                   curve=[dict(K=c['K'], residual=c['residual'], part=P.pstr(c['part'])) for c in cur['curve']],
                   cross=fit.cross, groups=fit.groups)
        if bench == 'processbench':
            rec.update(P.pb_parts(flags, dv.lab))
        log.write(json.dumps(rec) + '\n'); log.flush()
        rows_out.append(rec)
        if b % 25 == 0:
            print(bench, b, round(time.time() - t0, 1), 's', 'K', fit.K, P.pstr(fit.part), round(m, 3), flush=True)
    log.close()
    ms = np.array([r['metric'] for r in rows_out])
    print(bench, 'done', draws, 'draws', round(time.time() - t0, 1), 's; metric quantiles',
          np.round(np.quantile(ms, [0, .05, .25, .5, .75, .95, 1]), 3).tolist(), flush=True)
    return dict(draws=draws, seed=SEED[bench], k=k, seconds=time.time() - t0, rows=rows_out)


def main():
    benches = sys.argv[1:] or ['processbench', 'prmbench']
    for bench in benches:
        out = run(bench, DRAWS[bench])
        P.save(P.OUT / f'bootstrap_{bench}.json', out)


if __name__ == '__main__':
    main()
