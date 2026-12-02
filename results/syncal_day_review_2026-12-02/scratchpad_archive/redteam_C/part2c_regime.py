"""Part 2c: is the PB gain a discrete L-SML grouping switch in the global head? (diagnostic only)
1. Head-2 L-SML partition (K, groups) for the real and zero tables.
2. ORIGINAL matrix (no position correction, no answer-z): drop dominant_freq16 (col 9) and/or bocpd_p0 (col 10)
   from the global head (constant column -> dropped by the L-SML guard), same count transfer, PB/PRMB deltas."""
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
Phase = R.Phase


def main():
    res = {}
    with TemporaryDirectory(dir=C.SCRATCH, prefix='rtc-') as tmp:
        _, transform = Pos.load_transforms(P.BUNDLE / 'code.zip', Path(tmp))
        for bench in ('processbench', 'prmbench'):
            with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as z:
                raw_dev, act_dev, off_dev, s2_orig = z['raw'], z['act'].astype(bool), z['off'], z['score2']
            fd, ft = C.frozen(bench, 'dev'), C.frozen(bench, 'test')
            pool_test, _, _ = G.full_pool(bench, 'test')
            raw_test = D.readout(pool_test)
            lab = {'dev': C.labels(bench, 'dev'), 'test': C.labels(bench, 'test')}
            boots = {s: Pos.Boot(lab[s].group, draws=2000, seed=20261118) for s in ('dev', 'test')}
            metric = 'F1' if bench == 'processbench' else 'PRMScore'
            gap = {'dev': fd['gap'].astype(bool), 'test': ft['gap'].astype(bool)}
            syn = {'dev': fd['syncal_frozen'].astype(bool), 'test': ft['syncal_frozen'].astype(bool)}
            off = {'dev': off_dev, 'test': pool_test.off}

            def score(side, flags):
                return RA.score_flags(lab[side], flags, boots[side].W, boots[side].gi, L.pb_predict(flags, lab[side].off))
            base = {s: score(s, syn[s]) for s in ('dev', 'test')}
            rec = {}
            pool_dev = P.posns(off_dev)
            real = {n: transform.pos_table(raw_dev[:, j], pool_dev) for n, j in Pos.COLS.items()}
            zero = {n: {j: 0.0 for j in range(10)} for n in Pos.COLS}
            for name, tab in (('real_table', real), ('zero_table', zero)):
                m = R.center(raw_dev, pool_dev, tab, transform)
                rg = L.RankGauss(m, act_dev)
                _, (w1, w2), fits = Phase.fit_maps(L.r0_cols(m, act_dev, off_dev), rg(m, act_dev), 'lsml')
                rec[name] = dict(head2_K=fits[1]['K'], head2_groups=fits[1]['groups'])
            variants = {'original_all16': (), 'original_drop_domfreq_bocpd': (9, 10), 'original_drop_domfreq': (9,),
                        'original_drop_bocpd': (10,)}
            for name, cols in variants.items():
                rd_, rt_ = raw_dev.copy(), raw_test.copy()
                rd_[:, list(cols)] = 0.0; rt_[:, list(cols)] = 0.0
                rg = L.RankGauss(rd_, act_dev)
                (s1, s2), (w1, w2), fits = Phase.fit_maps(L.r0_cols(rd_, act_dev, off_dev), rg(rd_, act_dev), 'lsml')
                if not cols:
                    assert np.abs(s2 - s2_orig).max() < 1e-9
                st = rg(rt_, pool_test.act) @ np.asarray(w2)
                v = dict(head2_K=fits[1]['K'], head2_groups=fits[1]['groups'], w2=[round(float(x), 4) for x in w2])
                for side, s in (('dev', s2), ('test', st)):
                    k = G.syncal_count(bench, syn[side], off[side])
                    flags = G.transfer(bench, gap[side], s, k, off[side])[1]
                    sc = score(side, flags)
                    v[side] = dict(metric=sc[metric], vs_syncal=RA.diff_ci(sc, base[side], metric),
                                   flags_equal_syncal=bool(np.array_equal(flags, syn[side])))
                rec[name] = v
                print(bench, name, 'K', v['head2_K'], {s: (round(v[s]['metric'], 3), round(v[s]['vs_syncal']['delta'], 3),
                                                         [round(x, 2) for x in v[s]['vs_syncal']['ci']], v[s]['flags_equal_syncal'])
                                                     for s in ('dev', 'test')}, flush=True)
            print(bench, 'real/zero partitions', json.dumps({k: rec[k] for k in ('real_table', 'zero_table')}), flush=True)
            res[bench] = rec
    (C.SCRATCH / 'part2c_regime.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
