"""Stage 5: summary tables from parity.json, math.json, bootstrap_*.json and perturb.json (dev only)."""
import json
from collections import Counter

import numpy as np

import ps_common as P

Q = (0, .025, .05, .25, .5, .75, .95, .975, 1)


def eta2(values, labels):
    v = np.asarray(values, float); lab = np.asarray(labels)
    grand = v.mean(); ss_t = ((v - grand) ** 2).sum()
    ss_b = sum(((v[lab == g].mean() - grand) ** 2) * (lab == g).sum() for g in np.unique(lab))
    return float(ss_b / ss_t) if ss_t > 0 else float('nan')


def pct_rank(dist, x):
    d = np.asarray(dist)
    return dict(share_below=float(np.mean(d < x)), share_ge=float(np.mean(d >= x)))


def by_partition(rows, key='metric', top=12):
    cnt = Counter(r['part'] for r in rows)
    out = []
    for part, n in cnt.most_common(top):
        v = np.array([r[key] for r in rows if r['part'] == part])
        K = rows[[r['part'] for r in rows].index(part)]['K']
        w9 = np.median([r['w2'][9] for r in rows if r['part'] == part])
        w10 = np.median([r['w2'][10] for r in rows if r['part'] == part])
        dig = np.median([np.mean(r['w2'][13:16]) for r in rows if r['part'] == part])
        out.append(dict(part=part, K=int(K), n=int(n), share=n / len(rows), median=float(np.median(v)),
                        q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)), min=float(v.min()),
                        max=float(v.max()), w9_median=float(w9), w10_median=float(w10), digit_mean_median=float(dig)))
    return out


def main():
    parity = json.loads((P.OUT / 'parity.json').read_text())
    math = json.loads((P.OUT / 'math.json').read_text())
    pert = json.loads((P.OUT / 'perturb.json').read_text())
    summary = {}
    for bench in ('processbench', 'prmbench'):
        boot = json.loads((P.OUT / f'bootstrap_{bench}.json').read_text())
        rows = boot['rows']
        m = np.array([r['metric'] for r in rows]); mf = np.array([r['metric_fullref'] for r in rows])
        mm = math[bench]
        syn_part = mm['chosen']['part']
        base = mm['syncal']['metric']
        arms = mm['arms']
        named = {'SynCal (full-dev fit)': base}
        named.update({name: a['metric'] for name, a in arms.items() if name in ('real_table', 'zero_table')})
        perm = np.array([a['metric'] for n, a in arms.items() if n.startswith('perm')])
        named['permuted tables (median of 20)'] = float(np.median(perm))
        noise = {n: a['metric'] for n, a in arms.items() if n.startswith('noise')}
        named['noise arms (min of 10)'] = min(noise.values()); named['noise arms (max of 10)'] = max(noise.values())
        Ks = Counter(r['K'] for r in rows)
        w9 = np.array([r['w2'][9] for r in rows]); w10 = np.array([r['w2'][10] for r in rows])
        dig = np.array([np.mean(r['w2'][13:16]) for r in rows])
        singleton9 = np.array(['|9|' in f"|{r['part']}|" for r in rows])
        rel = np.array([r['rel_gap'] for r in rows])
        rec = dict(
            draws=len(rows), k=boot['k'], syncal_metric=base, syncal_part=syn_part,
            K_distribution={int(k): int(v) for k, v in sorted(Ks.items())},
            share_syncal_partition=float(np.mean([r['part'] == syn_part for r in rows])),
            n_distinct_partitions=int(len(set(r['part'] for r in rows))),
            metric_quantiles={str(q): float(np.quantile(m, q)) for q in Q}, metric_mean=float(m.mean()),
            metric_sd=float(m.std(ddof=1)),
            metric_fullref_quantiles={str(q): float(np.quantile(mf, q)) for q in Q},
            corr_metric_vs_fullref=float(np.corrcoef(m, mf)[0, 1]),
            eta2_partition=eta2(m, [r['part'] for r in rows]), eta2_K=eta2(m, [r['K'] for r in rows]),
            eta2_col9_singleton=eta2(m, singleton9),
            share_col9_singleton=float(singleton9.mean()),
            metric_col9_singleton=dict(median=float(np.median(m[singleton9])) if singleton9.any() else None,
                                       n=int(singleton9.sum())),
            metric_col9_grouped=dict(median=float(np.median(m[~singleton9])) if (~singleton9).any() else None,
                                     n=int((~singleton9).sum())),
            corr_metric=dict(w9=float(np.corrcoef(m, w9)[0, 1]), w10=float(np.corrcoef(m, w10)[0, 1]),
                             digit_mean=float(np.corrcoef(m, dig)[0, 1])),
            w9_quantiles=[float(np.quantile(w9, q)) for q in (.05, .5, .95)],
            w10_quantiles=[float(np.quantile(w10, q)) for q in (.05, .5, .95)],
            digit_quantiles=[float(np.quantile(dig, q)) for q in (.05, .5, .95)],
            rel_gap_quantiles=[float(np.quantile(rel, q)) for q in (.05, .25, .5, .75, .95)],
            share_rel_gap_below_1e3=float(np.mean(rel < 1e-3)),
            by_partition=by_partition(rows),
            named={k: dict(metric=v, **pct_rank(m, v)) for k, v in named.items()},
            noise_arms={k: dict(metric=v, **pct_rank(m, v)) for k, v in noise.items()},
        )
        if bench == 'processbench':
            rec['share_ge_45.87'] = float(np.mean(m >= 45.87)); rec['n_ge_45.87'] = int(np.sum(m >= 45.87))
            rec['share_ge_44.9'] = float(np.mean(m >= 44.9)); rec['n_ge_44.9'] = int(np.sum(m >= 44.9))
            rec['share_le_43.636'] = float(np.mean(m <= base + 1e-9))
        else:
            rec['share_ge_syncal'] = float(np.mean(m >= base))
        # perturbations
        pr = pert[bench]['rows']
        ptab = []
        for space in ('x2', 'raw'):
            for eps in sorted(set(x['eps'] for x in pr if x['space'] == space)):
                for mode in ('all16', 'three_non_trio'):
                    sel = [x for x in pr if x['space'] == space and x['eps'] == eps and x['mode'] == mode]
                    if not sel:
                        continue
                    v = np.array([x['metric'] for x in sel])
                    parts = Counter(x['part'] for x in sel)
                    ptab.append(dict(space=space, eps=eps, mode=mode, n=len(sel),
                                     n_changed=int(sum(x['changed'] for x in sel)),
                                     partitions={p: int(c) for p, c in parts.most_common()},
                                     metric_min=float(v.min()), metric_median=float(np.median(v)),
                                     metric_max=float(v.max()),
                                     min_corr_x2=(float(min(x['x2_change']['min_corr_x2'] for x in sel))
                                                  if space == 'raw' else None)))
        rec['perturbation'] = ptab
        summary[bench] = rec
        # ---- print
        print('=' * 100); print(bench, 'bootstrap draws', len(rows), 'SynCal', round(base, 3), syn_part)
        print('K distribution', rec['K_distribution'], 'share SynCal partition', round(rec['share_syncal_partition'], 3),
              'distinct partitions', rec['n_distinct_partitions'])
        print('metric quantiles', {k: round(v, 3) for k, v in rec['metric_quantiles'].items()}, 'sd', round(rec['metric_sd'], 3))
        print('metric (full-pool RankGauss ref) quantiles', {k: round(v, 3) for k, v in rec['metric_fullref_quantiles'].items()})
        print('eta2 partition', round(rec['eta2_partition'], 3), 'eta2 K', round(rec['eta2_K'], 3),
              'eta2 col9 singleton', round(rec['eta2_col9_singleton'], 3), 'share col9 singleton', round(rec['share_col9_singleton'], 3))
        print('corr metric vs w9/w10/digits', {k: round(v, 3) for k, v in rec['corr_metric'].items()})
        print('w9 q05/50/95', np.round(rec['w9_quantiles'], 3), 'w10', np.round(rec['w10_quantiles'], 3),
              'digits', np.round(rec['digit_quantiles'], 3))
        print('rel gap quantiles', ['%.1e' % x for x in rec['rel_gap_quantiles']], 'share < 1e-3', round(rec['share_rel_gap_below_1e3'], 3))
        for b in rec['by_partition']:
            print('  K%d n=%3d med %.3f [%.3f, %.3f] min %.3f max %.3f w9 %.3f w10 %.3f dig %.3f  %s' % (
                b['K'], b['n'], b['median'], b['q25'], b['q75'], b['min'], b['max'], b['w9_median'], b['w10_median'],
                b['digit_mean_median'], b['part']))
        for k, v in rec['named'].items():
            print('  named', k, round(v['metric'], 3), 'share of refits >= it', round(v['share_ge'], 3))
        for k, v in rec['noise_arms'].items():
            print('  noise', k, round(v['metric'], 3), 'share >=', round(v['share_ge'], 3))
        if bench == 'processbench':
            print('share >= 45.87', rec['share_ge_45.87'], 'n', rec['n_ge_45.87'], '| share >= 44.9', rec['share_ge_44.9'],
                  'n', rec['n_ge_44.9'], '| share <= SynCal', round(rec['share_le_43.636'], 3))
        for t in ptab:
            print('  perturb', t['space'], t['eps'], t['mode'], 'changed %d/%d' % (t['n_changed'], t['n']),
                  'metric %.3f/%.3f/%.3f' % (t['metric_min'], t['metric_median'], t['metric_max']),
                  'min corr' if t['min_corr_x2'] is not None else '', t['min_corr_x2'] if t['min_corr_x2'] is not None else '',
                  list(t['partitions'].items())[:3])
    summary['parity'] = {b: dict(K=parity[b]['K'], partition=parity[b]['partition'], metric_frozen=parity[b]['metric_frozen_tau'],
                                 metric_count=parity[b]['metric_count'], w2_maxabs=parity[b]['w2_maxabs_vs_frozen'])
                         for b in ('processbench', 'prmbench')}
    P.save(P.OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
