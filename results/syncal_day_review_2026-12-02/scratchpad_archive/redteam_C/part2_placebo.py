"""Part 2: placebo of the correction itself. Re-run the corrected-global pipeline (dev-fitted tables + maps, test
transfer at SynCal's operating point) with (i) the real dev table, (ii) a zero table (answer-z only), (iii) 20 random
permutations of the table across the 10 position buckets (same permutation for the three columns), plus a mechanism
control (iv): the three columns replaced by iid N(0,1) noise before the same correction (answer-z of noise)."""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
                   '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/redteam_C')
import rt_common as C  # noqa: E402

G, Pos, L, D, R = C.G, C.Pos, C.L, C.D, C.R
COLS = Pos.COLS                      # {'chosen_surprisal': 2, 'realized_z': 11, 'realized_drv': 12}
SHORT = dict(chosen_surprisal='cs', realized_z='rz', realized_drv='rd')
BUNDLE = C.ROOT / 'local_cache' / 'rz_bundle_a424b15d'


def posns(off):
    return SimpleNamespace(off=off, pos=np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off)))


def metric(bench, flags, lab):
    if bench == 'processbench':
        return C.pb_f1_indep(C.first_flag(flags, lab.off), lab.lab, lab.sub)
    return C.prmscore_indep(lab.err, flags, lab.keep)


def run_variant(bench, ctx, table, raw_dev=None, raw_test=None):
    raw_dev = ctx['raw_dev'] if raw_dev is None else raw_dev
    raw_test = ctx['raw_test'] if raw_test is None else raw_test
    tr = ctx['transform']
    m_dev = R.center(raw_dev, ctx['pool_dev'], table, tr)
    maps = G.fit_maps(m_dev, ctx['act_dev'], ctx['off_dev'], 'lsml')
    s_dev = maps.s2
    m_test = R.center(raw_test, ctx['pool_test'], table, tr)
    s_test = maps.rg(m_test, ctx['pool_test'].act) @ maps.w2
    out = dict(w2=maps.w2.tolist())
    for side, s, off, gap, syn, lab in (('dev', s_dev, ctx['off_dev'], ctx['gap_dev'], ctx['syn_dev'], ctx['lab_dev']),
                                        ('test', s_test, ctx['off_test'], ctx['gap_test'], ctx['syn_test'],
                                         ctx['lab_test'])):
        k = G.syncal_count(bench, syn, off)
        tau, flags, info = G.transfer(bench, gap, s, k, off)
        val = metric(bench, flags, lab)
        out[side] = dict(k=k, tau=tau, achieved=info['achieved'], tie=info['tie'], metric=val,
                         delta=val - ctx[f'base_{side}'])
    return out, s_dev, s_test


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261202)
    perms = []
    while len(perms) < 20:
        p = rng.permutation(10)
        if not np.array_equal(p, np.arange(10)):
            perms.append(p)
    ref_tables = json.loads((BUNDLE / 'frozen/token_level/TABLES.json').read_text())
    result = dict(perms=[p.tolist() for p in perms], benchmarks={})
    with TemporaryDirectory(dir=C.SCRATCH, prefix='rtc-') as tmp:
        token_module, transform = Pos.load_transforms(BUNDLE / 'code.zip', Path(tmp))
        for bench in ('processbench', 'prmbench'):
            with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as z:
                raw_dev, act_dev, off_dev = z['raw'], z['act'].astype(bool), z['off']
                uids_dev = z['uids'].astype(str)
            fd, ft = C.frozen(bench, 'dev'), C.frozen(bench, 'test')
            assert np.array_equal(fd['uids'], uids_dev) and np.array_equal(fd['off'], off_dev)
            pool_test, uids_test, _ = G.full_pool(bench, 'test')
            assert np.array_equal(uids_test, ft['uids']) and np.array_equal(pool_test.off, ft['off'])
            raw_test = D.readout(pool_test)
            lab_dev, lab_test = C.labels(bench, 'dev'), C.labels(bench, 'test')
            assert np.array_equal(lab_dev.uids, uids_dev) and np.array_equal(lab_test.uids, uids_test)
            ctx = dict(transform=transform, raw_dev=raw_dev, act_dev=act_dev, off_dev=off_dev, pool_dev=posns(off_dev),
                       raw_test=raw_test, pool_test=pool_test, off_test=pool_test.off,
                       gap_dev=fd['gap'].astype(bool), gap_test=ft['gap'].astype(bool),
                       syn_dev=fd['syncal_frozen'].astype(bool), syn_test=ft['syncal_frozen'].astype(bool),
                       lab_dev=lab_dev, lab_test=lab_test)
            ctx['base_dev'] = metric(bench, ctx['syn_dev'], lab_dev)
            ctx['base_test'] = metric(bench, ctx['syn_test'], lab_test)
            # (i) real table, refitted from the dev raw matrix, checked against the transferred TABLES.json
            real = {name: transform.pos_table(raw_dev[:, j], ctx['pool_dev']) for name, j in COLS.items()}
            ref = ref_tables[f'{bench}/dev/T1_pos_median']
            for name in COLS:
                exp = {int(k): v for k, v in ref[SHORT[name]].items()}
                assert real[name].keys() == exp.keys()
                assert max(abs(real[name][k] - exp[k]) for k in exp) < 1e-10
            rec = dict(base=dict(dev=ctx['base_dev'], test=ctx['base_test']),
                       table_real={n: [real[n][j] for j in range(10)] for n in COLS})
            out, s_dev, s_test = run_variant(bench, ctx, real)
            rec['parity'] = dict(dev_score_maxabs=float(np.abs(s_dev - fd['score_corrected']).max()),
                                 test_score_maxabs=float(np.abs(s_test - ft['score_corrected']).max()))
            assert rec['parity']['dev_score_maxabs'] < 1e-9 and rec['parity']['test_score_maxabs'] < 1e-9, rec['parity']
            for side, f in (('dev', fd), ('test', ft)):
                k = G.syncal_count(bench, ctx[f'syn_{side}'], ctx[f'off_{side}'])
                _, flags, _ = G.transfer(bench, ctx[f'gap_{side}'], s_dev if side == 'dev' else s_test, k, ctx[f'off_{side}'])
                assert np.array_equal(flags, f['corrected_global'].astype(bool)), side
            rec['real'] = out
            print(bench, 'real', {s: (round(out[s]['metric'], 3), round(out[s]['delta'], 3)) for s in ('dev', 'test')},
                  flush=True)
            # (ii) zero table
            zero = {n: {j: 0.0 for j in range(10)} for n in COLS}
            rec['zero'], _, _ = run_variant(bench, ctx, zero)
            print(bench, 'zero', {s: round(rec['zero'][s]['delta'], 3) for s in ('dev', 'test')}, flush=True)
            # (iii) permuted tables
            rec['permuted'] = []
            for p in perms:
                tab = {n: {j: real[n][int(p[j])] for j in range(10)} for n in COLS}
                o, _, _ = run_variant(bench, ctx, tab)
                o['perm'] = p.tolist()
                rec['permuted'].append(o)
                print(bench, 'perm', p.tolist(), {s: round(o[s]['delta'], 3) for s in ('dev', 'test')}, flush=True)
            # (iv) mechanism control: iid noise in the three columns, then the same correction
            rec['noise'] = []
            for seed in range(5):
                nr = np.random.default_rng(1000 + seed)
                rd_, rt_ = raw_dev.copy(), raw_test.copy()
                for j in COLS.values():
                    rd_[:, j] = nr.standard_normal(len(rd_)); rt_[:, j] = nr.standard_normal(len(rt_))
                for label, tab in (('noise_zero_table', zero), ('noise_real_table', real)):
                    o, _, _ = run_variant(bench, ctx, tab, rd_, rt_)
                    o['seed'] = seed; o['kind'] = label
                    rec['noise'].append(o)
                    print(bench, label, seed, {s: round(o[s]['delta'], 3) for s in ('dev', 'test')}, flush=True)
            pd_ = np.array([o['dev']['delta'] for o in rec['permuted']])
            pt_ = np.array([o['test']['delta'] for o in rec['permuted']])
            rec['permuted_summary'] = dict(
                dev=dict(min=float(pd_.min()), median=float(np.median(pd_)), max=float(pd_.max()),
                         n_ge_real=int(np.sum(pd_ >= out['dev']['delta']))),
                test=dict(min=float(pt_.min()), median=float(np.median(pt_)), max=float(pt_.max()),
                          n_ge_real=int(np.sum(pt_ >= out['test']['delta']))))
            result['benchmarks'][bench] = rec
            print(bench, 'permuted summary', rec['permuted_summary'], flush=True)
    result['seconds'] = time.time() - t0
    (C.SCRATCH / 'part2_placebo.json').write_text(json.dumps(result, indent=1))
    print('done', result['seconds'])


if __name__ == '__main__':
    main()
