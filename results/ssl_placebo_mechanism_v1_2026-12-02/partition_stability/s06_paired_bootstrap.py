"""Stage 6: paired question-group bootstrap of four head-2 variants on the SAME resamples (PB dev only).

Arms: original (SynCal's head 2), real_table (the position table is RE-ESTIMATED on each resample, then centering,
RankGauss reference and L-SML are refitted), zero_table (answer-z only), noise0_zero_table (the red-team noise seed 0
columns, built once on the full dev pool). Each refit is applied to the full dev pool at SynCal's matched count.
The resample stream is identical to s03_bootstrap.py (same seed), so the original arm's first draws must reproduce
bootstrap_processbench.jsonl exactly (checked). Stability diagnostic, not an out-of-sample estimate.
"""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import ps_common as P

BENCH = 'processbench'
DRAWS = 200
SEED = 20261202          # = s03_bootstrap.SEED['processbench']


def fit_apply(M_fit, act_fit, off_fit, M_full, dv, k):
    rg = P.L.RankGauss(M_fit, act_fit)
    x2 = rg(M_fit, act_fit)
    s1 = P.head1_score(M_fit, act_fit, off_fit)
    fit = P.head2_fit(x2, s1)
    sg = rg(M_full, dv.act) @ fit.w2
    tau, flags, info = P.G.transfer(BENCH, dv.gap, sg, k, dv.off)
    return dict(K=fit.K, part=P.pstr(fit.part), metric=P.metric(BENCH, flags, dv.lab), w9=float(fit.w2[9]),
                w10=float(fit.w2[10]), digit_mean=float(np.mean(fit.w2[13:16])))


def main():
    t0 = time.time()
    dv = P.load_dev(BENCH)
    k = P.G.syncal_count(BENCH, dv.syn, dv.off)
    ref_rows = [json.loads(line) for line in (P.OUT / 'bootstrap_processbench.jsonl').open()]
    out = []
    with TemporaryDirectory(dir=P.TMP, prefix='ps-') as tmp:
        _, transform = P.Pos.load_transforms(P.BUNDLE / 'code.zip', Path(tmp))
        arms_full, _ = P.named_arm_matrices(BENCH, dv, transform)
        pool_full = P.posns(dv.off)
        zero = {n: {j: 0.0 for j in range(10)} for n in P.Pos.COLS}
        M_zero, M_noise = arms_full['zero_table'], arms_full['noise0_zero_table']
        rng = np.random.default_rng(SEED)
        log = (P.OUT / 'paired_bootstrap_processbench.jsonl').open('w')
        for b in range(DRAWS):
            answers, rows, off_b = P.group_bootstrap_rows(dv.group, dv.off, rng)
            act_b = dv.act[rows]
            raw_b = dv.raw[rows]
            pool_b = P.posns(off_b)
            rec = dict(b=b)
            rec['original'] = fit_apply(raw_b, act_b, off_b, dv.raw, dv, k)
            table_b = {n: transform.pos_table(raw_b[:, j], pool_b) for n, j in P.Pos.COLS.items()}
            M_real_b = P.R.center(raw_b, pool_b, table_b, transform)
            M_real_full = P.R.center(dv.raw, pool_full, table_b, transform)
            rec['real_table'] = fit_apply(M_real_b, act_b, off_b, M_real_full, dv, k)
            rec['real_table']['table_step0'] = {n: table_b[n][0] for n in table_b}
            rec['zero_table'] = fit_apply(M_zero[rows], act_b, off_b, M_zero, dv, k)
            rec['noise0_zero_table'] = fit_apply(M_noise[rows], act_b, off_b, M_noise, dv, k)
            ref = ref_rows[b]
            assert ref['part'] == rec['original']['part'] and abs(ref['metric'] - rec['original']['metric']) < 1e-12, b
            log.write(json.dumps(rec) + '\n'); log.flush()
            out.append(rec)
            if b % 25 == 0:
                print(b, round(time.time() - t0, 1), 's', {a: (rec[a]['K'], round(rec[a]['metric'], 3))
                                                         for a in ('original', 'real_table', 'zero_table',
                                                                   'noise0_zero_table')}, flush=True)
        log.close()
    arms = ('original', 'real_table', 'zero_table', 'noise0_zero_table')
    summ = {}
    for a in arms:
        v = np.array([r[a]['metric'] for r in out])
        summ[a] = dict(quantiles={str(q): float(np.quantile(v, q)) for q in (0, .025, .05, .25, .5, .75, .95, .975, 1)},
                       mean=float(v.mean()), sd=float(v.std(ddof=1)),
                       K={int(kk): int(np.sum([r[a]['K'] == kk for r in out])) for kk in sorted(set(r[a]['K'] for r in out))},
                       top_partitions=sorted(((p, int(np.sum([r[a]['part'] == p for r in out])),
                                               float(np.median([r[a]['metric'] for r in out if r[a]['part'] == p])))
                                              for p in set(r[a]['part'] for r in out)), key=lambda t: -t[1])[:6])
        if a != 'original':
            d = v - np.array([r['original']['metric'] for r in out])
            summ[a]['paired_delta_vs_original'] = dict(
                quantiles={str(q): float(np.quantile(d, q)) for q in (0, .025, .05, .25, .5, .75, .95, .975, 1)},
                share_positive=float(np.mean(d > 0)), mean=float(d.mean()))
    res = dict(draws=DRAWS, seed=SEED, k=k, seconds=time.time() - t0, summary=summ)
    P.save(P.OUT / 'paired_bootstrap_processbench.json', res)
    for a in arms:
        s = summ[a]
        print(a, 'F1 q', {q: round(x, 3) for q, x in s['quantiles'].items()}, 'K', s['K'])
        for p in s['top_partitions']:
            print('    ', p[1], round(p[2], 3), p[0])
        if 'paired_delta_vs_original' in s:
            print('   paired delta q', {q: round(x, 3) for q, x in s['paired_delta_vs_original']['quantiles'].items()},
                  'share > 0', s['paired_delta_vs_original']['share_positive'])
    print('done', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
