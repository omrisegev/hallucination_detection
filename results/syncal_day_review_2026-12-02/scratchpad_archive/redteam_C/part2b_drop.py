"""Part 2b: is the 'correction' just removal of the three columns? Same pipeline, with the column(s) set to a constant
(so the L-SML guard drops them), zero table. Paired bootstrap (2000 draws, seed 20261118) vs syncal and vs the real arm."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
                   '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/redteam_C')
import rt_common as C  # noqa: E402
import part2_placebo as P  # noqa: E402

G, Pos, L, D, R, RA = C.G, C.Pos, C.L, C.D, C.R, C.RA


def flags_for(bench, ctx, table, raw_dev, raw_test):
    tr = ctx['transform']
    maps = G.fit_maps(R.center(raw_dev, ctx['pool_dev'], table, tr), ctx['act_dev'], ctx['off_dev'], 'lsml')
    s_test = maps.rg(R.center(raw_test, ctx['pool_test'], table, tr), ctx['pool_test'].act) @ maps.w2
    out = {}
    for side, s in (('dev', maps.s2), ('test', s_test)):
        k = G.syncal_count(bench, ctx[f'syn_{side}'], ctx[f'off_{side}'])
        out[side] = G.transfer(bench, ctx[f'gap_{side}'], s, k, ctx[f'off_{side}'])[1]
    return out, maps.w2


def main():
    res = {}
    with TemporaryDirectory(dir=C.SCRATCH, prefix='rtc-') as tmp:
        _, transform = Pos.load_transforms(P.BUNDLE / 'code.zip', Path(tmp))
        for bench in ('processbench', 'prmbench'):
            with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as z:
                raw_dev, act_dev, off_dev = z['raw'], z['act'].astype(bool), z['off']
            fd, ft = C.frozen(bench, 'dev'), C.frozen(bench, 'test')
            pool_test, _, _ = G.full_pool(bench, 'test')
            raw_test = D.readout(pool_test)
            lab = {'dev': C.labels(bench, 'dev'), 'test': C.labels(bench, 'test')}
            ctx = dict(transform=transform, pool_dev=P.posns(off_dev), act_dev=act_dev, off_dev=off_dev,
                       pool_test=pool_test, off_test=pool_test.off, gap_dev=fd['gap'].astype(bool),
                       gap_test=ft['gap'].astype(bool), syn_dev=fd['syncal_frozen'].astype(bool),
                       syn_test=ft['syncal_frozen'].astype(bool))
            zero = {n: {j: 0.0 for j in range(10)} for n in Pos.COLS}
            variants = {'drop3': (2, 11, 12), 'drop_cs': (2,), 'drop_rz': (11,), 'drop_rd': (12,)}
            rec = {}
            metric = 'F1' if bench == 'processbench' else 'PRMScore'
            boots = {s: Pos.Boot(lab[s].group, draws=2000, seed=20261118) for s in ('dev', 'test')}

            def score(side, flags):
                return RA.score_flags(lab[side], flags, boots[side].W, boots[side].gi, L.pb_predict(flags, lab[side].off))
            base = {s: score(s, ctx[f'syn_{s}']) for s in ('dev', 'test')}
            real = {s: score(s, (fd if s == 'dev' else ft)['corrected_global'].astype(bool)) for s in ('dev', 'test')}
            for name, cols in variants.items():
                rd_, rt_ = raw_dev.copy(), raw_test.copy()
                rd_[:, list(cols)] = 0.0; rt_[:, list(cols)] = 0.0
                fl, w2 = flags_for(bench, ctx, zero, rd_, rt_)
                v = {}
                for s in ('dev', 'test'):
                    sc = score(s, fl[s])
                    v[s] = dict(metric=sc[metric], vs_syncal=RA.diff_ci(sc, base[s], metric),
                                real_minus_variant=RA.diff_ci(real[s], sc, metric),
                                flags_equal_real=bool(np.array_equal(fl[s], ((fd if s == 'dev' else ft)['corrected_global']).astype(bool))))
                    if bench == 'processbench':
                        ps = L.pb_predict(fl[s], lab[s].off)
                        pr = L.pb_predict(((fd if s == 'dev' else ft)['corrected_global']).astype(bool), lab[s].off)
                        v[s]['preds_differ_from_real'] = int((ps != pr).sum())
                v['w2_dropped'] = [float(w2[j]) for j in cols]
                rec[name] = v
                print(bench, name, json.dumps({s: dict(metric=round(v[s]['metric'], 3),
                                                       vs_syncal=(round(v[s]['vs_syncal']['delta'], 3), [round(x, 2) for x in v[s]['vs_syncal']['ci']]),
                                                       real_minus=(round(v[s]['real_minus_variant']['delta'], 3), [round(x, 2) for x in v[s]['real_minus_variant']['ci']]))
                                               for s in ('dev', 'test')}), flush=True)
            res[bench] = rec
    (C.SCRATCH / 'part2b_drop.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
