"""Stage B2: score every frozen arm once, from the frozen arrays. DEV SIDE ONLY.

Order of the one real run:
1. check every hash in FREEZE.json (protocol, code, modules, inputs, frozen arrays and B1 records);
2. read the dev labels through lib.labels (the dev replay npz, hashed in FREEZE.json); rt_common.labels and
   ps_common.load_dev are replaced by functions that raise;
3. score the two existing reference rows and assert their Stage A values, before any new arm is scored;
4. score every frozen arm as frozen, then the declared contrasts, the P2 rank, the stability refits, the
   cross-fitted secondary and the secondary operating point.
Nothing is fitted here. Writes B2_SCORES.json (exclusive create).

Usage:  .venv/bin/python -B stageB2_score.py
        .venv/bin/python -B stageB2_score.py --smoke OUT.json   (synthetic labels, no real label read; a code test
                                                                that writes OUT.json outside this folder)
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import lib

P, G, L, RA = lib.P, lib.G, lib.L, lib.RA
SMOKE = '--smoke' in sys.argv
KEY = {'processbench': 'F1', 'prmbench': 'PRMScore'}
MARGIN = {'processbench': 0.0, 'prmbench': lib.MARGIN_PRMB}
STAGE_A = lib.load_json(lib.HERE / 'stageA_parity.json')
STAGE_A_METRIC = {'processbench': dict(R1=43.636, R2=45.874), 'prmbench': dict(R1=68.910, R2=68.661)}
P2 = [f'P2_{i:02d}' for i in range(lib.N_P2)]
P3 = [f'P3_{s}' for s in lib.P3_SEEDS]
PRIMARY = ['R1', 'R2', 'C', 'S1', 'S2', 'R3', 'R3b', 'P1_last', 'P1_step1'] + P2 + P3
SECONDARY = ['C_recal', 'S1_recal', 'S2_recal']
XFIT = ['C_xfit', 'S1_xfit', 'SynCal_xfit']
CONTRASTS = ([('C', 'S1'), ('S2', 'R1'), ('S1', 'R1'), ('C', 'R2'), ('C', 'R3'), ('R3', 'R3b'),
              ('C', 'P1_last'), ('C', 'P1_step1')] + [('C', p) for p in P3]
             + [('C_recal', 'R1'), ('S1_recal', 'R1'), ('S2_recal', 'R1'), ('C_xfit', 'SynCal_xfit')])
FAILED_CHECKS = []


def forbid(*args, **kwargs):
    raise RuntimeError('Stage B2 reads dev labels only through lib.labels')


P.load_dev = forbid
lib.C.labels = forbid


def check(cond, what):
    """A label-dependent parity check: raises in the real run, is recorded in the smoke run (synthetic labels)."""
    if not cond:
        if not SMOKE:
            raise AssertionError(what)
        FAILED_CHECKS.append(str(what))


def verify_hashes():
    freeze = lib.load_json(lib.HERE / 'FREEZE.json')
    n = 0
    assert freeze['labels_read'] is False and freeze['protocol_sha256'] == lib.sha(lib.HERE / 'PROTOCOL.md')
    n += 1
    for name, h in freeze['code_sha256'].items():
        assert lib.sha(lib.HERE / name) == h, name
        n += 1
    loaded = {name: sys.modules[name].__file__ for name in ('ps_common', 'rt_common', 'ssl_lib', 'ssl_data',
                                                            'run_analysis', 'ssl_stages')}
    loaded.update(G_run=G.__file__, R_run=lib.R.__file__, Pos_run=lib.Pos.__file__, Phase=lib.Phase.__file__,
                  A_run=lib.A.__file__, fusion_utils=lib.FU.__file__)
    for name, rec in freeze['modules_sha256'].items():
        assert loaded[name] == rec['path'] and lib.sha(rec['path']) == rec['sha256'], name
        n += 1
    for rel, h in freeze['inputs_sha256'].items():
        assert lib.sha(lib.ROOT / rel) == h, rel
        n += 1
    for bench, rec in freeze['benchmarks'].items():
        for name, h in rec['files'].items():
            assert lib.sha(lib.HERE / name) == h, name
            n += 1
    return freeze, n


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def real_labels(bench, fz):
    lab = lib.labels(bench)
    assert np.array_equal(lab.uids, fz['uids'].astype(str)) and np.array_equal(lab.off, fz['off'])
    return lab


def smoke_labels(bench, fz):
    """Synthetic labels with the real shapes (code test only): no correctness field is read."""
    f = lib.features(bench)
    assert np.array_equal(f.uids, fz['uids'].astype(str)) and np.array_equal(f.off, fz['off'])
    rng = np.random.default_rng(99)
    lens = np.diff(f.off)
    first = np.where(rng.random(len(lens)) < 0.4, -1, (rng.random(len(lens)) * lens).astype(int))
    rep = np.repeat(first, lens)
    err = (rep >= 0) & (f.pos >= rep) & (rng.random(f.off[-1]) < 0.7)
    err[f.off[:-1][first >= 0] + first[first >= 0]] = True
    keep = rng.random(f.off[-1]) < 0.95
    return SimpleNamespace(bench=bench, uids=f.uids, off=f.off, lab=first, sub=f.sub, err=err, keep=keep,
                           group=f.group)


def parse(s):
    return P.canon([tuple(map(int, g.split(','))) for g in s.split('|')])


class Scorer:
    def __init__(self, lab):
        self.lab, self.key, self.b = lab, KEY[lab.bench], lib.boot(lab)
        self.data = SimpleNamespace(bench=lab.bench, off=lab.off, lab=lab.lab, sub=lab.sub, err=lab.err, keep=lab.keep)
        self.outs, self.rows = {}, {}

    def full(self, name, flags):
        flags = np.asarray(flags, bool)
        out = lib.score(self.lab, flags, self.b)
        pred = L.pb_predict(flags, self.lab.off)
        row = {k: v for k, v in out.items() if k != '_boot'}
        row.update(flagged_steps=int(flags.sum()), opened=int((pred >= 0).sum()), step0_first_flags=int((pred == 0).sum()))
        if self.lab.bench == 'processbench':
            parts = P.pb_parts(flags, self.lab)
            assert parts['opened'] == row['opened']
            m = L.pb_metrics(pred, self.lab.lab, self.lab.sub)
            row.update(exact_first_error_hits=parts['exact'], clean_unflagged=parts['clean'],
                       step0_first_flags_exact=int(((pred == 0) & (self.lab.lab == 0)).sum()),
                       per_subset={s: m[s] for s in L.SUBSETS})
        self.outs[name], self.rows[name] = out, row
        return row

    def point(self, flags):
        flags = np.asarray(flags, bool)
        value = RA.score_flags(self.data, flags)[self.key]
        indep = P.metric(self.lab.bench, flags, self.lab)
        assert abs(value - indep) < 1e-9, (value, indep)
        return float(value)

    def contrast(self, a, b, margin=0.0):
        c = lib.contrast(self.outs[a], self.outs[b], self.key, margin)
        d = self.outs[a]['_boot'][self.key] - self.outs[b]['_boot'][self.key]
        c.update(share_le_0=float(np.mean(d[1:] <= 0)), a=self.rows[a][self.key], b=self.rows[b][self.key])
        return c


def run_bench(bench, label_fn, freeze):
    t = lib.Timer()
    fz = load(lib.HERE / f'FROZEN_{bench}_dev.npz')
    st = load(lib.HERE / f'FROZEN_{bench}_stability.npz')
    assert np.array_equal(st['uids'], fz['uids']) and np.array_equal(st['off'], fz['off'])
    off, gap, k = fz['off'], fz['gap'].astype(bool), lib.K_SYNCAL[bench]
    rec_b1 = freeze['benchmarks'][bench]['arms']

    # label-free integrity of the frozen arrays: matched count, flags inside GAP, the B1 step-0 counts
    for name in PRIMARY + XFIT:
        assert G.syncal_count(bench, fz[f'flags_{name}'], off) == k, name
    for name in PRIMARY + SECONDARY + XFIT:
        assert not (fz[f'flags_{name}'] & ~gap).any(), name
    step0 = {name: int((L.pb_predict(fz[f'flags_{name}'], off) == 0).sum()) for name in PRIMARY + SECONDARY + XFIT}
    for name in PRIMARY:
        assert step0[name] == rec_b1['arms'][name]['step0_first_flags'], name
    for name in SECONDARY:
        assert step0[name] == rec_b1['secondary'][name[:-len('_recal')]]['step0_first_flags'], name
    for name in XFIT:
        assert step0[name] == rec_b1['cross_fit'][f'{name[:-len("_xfit")]}_step0_first_flags'], name

    lab = label_fn(bench, fz)
    sc = Scorer(lab)
    key = sc.key
    res = dict(metric=key, n_answers=int(len(off) - 1), n_steps=int(off[-1]), n_bootstrap_groups=int(len(sc.b.u)),
               draws=lib.DRAWS, seed=lib.SEED_BOOT, matched_count=k)

    # parity gate: the two existing reference rows reproduce their Stage A values before any new arm is scored
    for name in ('R1', 'R2'):
        row = sc.full(name, fz[f'flags_{name}'])
        check(abs(row[key] - STAGE_A_METRIC[bench][name]) < 5e-4, (bench, name, row[key]))
    ref = STAGE_A[bench]['labelled_reference_rows']['R2_vs_R1']
    c = sc.contrast('R2', 'R1')
    check(abs(c['delta'] - ref['delta']) < 1e-9 and np.allclose(c['ci'], ref['ci'], rtol=0, atol=1e-9),
          (bench, 'R2 vs R1', c['delta'], c['ci']))
    res['parity'] = dict(R1=sc.rows['R1'][key], R2=sc.rows['R2'][key], R2_vs_R1=c)

    # every frozen arm, scored as frozen
    for name in PRIMARY + SECONDARY + XFIT:
        if name not in sc.rows:
            sc.full(name, fz[f'flags_{name}'])
    res['arms'] = sc.rows

    # endpoint and declared contrasts
    res['primary'] = sc.contrast('C', 'R1', MARGIN[bench])
    res['contrasts'] = {f'{a} vs {b}': sc.contrast(a, b) for a, b in CONTRASTS}
    vals = np.array([sc.rows[p][key] for p in P2])
    cval = sc.rows['C'][key]
    res['p2_rank'] = dict(rank_of_C=int(1 + (vals > cval).sum()), of=len(P2) + 1, ties_with_C=int((vals == cval).sum()),
                          C=cval, min=float(vals.min()), median=float(np.median(vals)), max=float(vals.max()),
                          values=vals.tolist())

    # stability endpoint: the 200 frozen refits of each procedure, scored on the full dev pool (point values)
    res['stability'] = {}
    for j, name in enumerate(('syncal', 'C')):
        F = st[f'flags_{name}'].astype(bool)
        s0 = np.array([(L.pb_predict(F[i], off) == 0).sum() for i in range(len(F))])
        assert np.array_equal(s0, st['step0_first_flags'][:, j]), name
        counts = np.array([G.syncal_count(bench, F[i], off) for i in range(len(F))])
        v = np.array([sc.point(F[i]) for i in range(len(F))])
        full_part = rec_b1['arms']['S2']['partition'] if name == 'syncal' else rec_b1['consensus']['partition']
        parts = [str(p) for p in st[f'part_{name}']]
        res['stability'][name] = dict(
            n_refits=len(v), q05=float(np.percentile(v, 5)), q50=float(np.percentile(v, 50)),
            q95=float(np.percentile(v, 95)), sd=float(np.std(v, ddof=1)), mean=float(v.mean()),
            full_dev_partition=full_part, identical_to_full_dev_partition=float(np.mean([p == full_part for p in parts])),
            mean_ari=float(np.mean([lib.ari(parse(p), parse(full_part)) for p in parts])),
            ties=int(st['tie'][:, j].sum()), refits_off_count=int((counts != k).sum()),
            step0_first_flags_q05_q50_q95=np.percentile(s0, [5, 50, 95]).tolist(), values=v.tolist())
    res['seconds'] = t()
    return res


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def main():
    t = lib.Timer()
    freeze, n_hashes = verify_hashes()
    print('FREEZE.json: all', n_hashes, 'hashes match', flush=True)
    if SMOKE:
        lib.labels = forbid
        label_fn, out_path = smoke_labels, Path(sys.argv[sys.argv.index('--smoke') + 1]).resolve()
        assert lib.HERE not in out_path.parents, 'the smoke output must not land in this folder'
    else:
        label_fn, out_path = real_labels, lib.HERE / 'B2_SCORES.json'
    assert not out_path.exists(), out_path
    out = dict(stage='B2', candidate=freeze['candidate'], smoke=SMOKE, freeze_sha256=lib.sha(lib.HERE / 'FREEZE.json'),
               hashes_verified=n_hashes, script_sha256=lib.sha(Path(__file__).resolve()), benchmarks={})
    for bench in lib.BENCHES:
        out['benchmarks'][bench] = run_bench(bench, label_fn, freeze)
        print(bench, 'scored', out['benchmarks'][bench]['seconds'], 's', flush=True)
    pb, pr = out['benchmarks']['processbench']['primary'], out['benchmarks']['prmbench']['primary']
    strict = dict(pb_lower_bound=pb['ci'][0], prmb_lower_bound=pr['ci'][0], margin=lib.MARGIN_PRMB)
    strict['passes'] = bool(pb['ci'][0] > 0 and pr['ci'][0] > lib.MARGIN_PRMB)
    one_sided = dict(pb_share_le_0=pb['share_le_margin'], prmb_share_le_margin=pr['share_le_margin'], bar=0.05)
    one_sided['passes'] = bool(pb['share_le_margin'] < 0.05 and pr['share_le_margin'] < 0.05)
    out['verdicts'] = dict(strict=strict, one_sided=one_sided)
    out.update(labels_read=list(lib.LABELS_READ), failed_checks_smoke_only=FAILED_CHECKS, seconds=t())
    text = json.dumps(to_py(out), indent=1) + '\n'
    with out_path.open('x', encoding='utf-8') as handle:
        handle.write(text)
    print('written', out_path, lib.sha(out_path), flush=True)
    for bench, name in (('processbench', 'PB F1'), ('prmbench', 'PRMScore')):
        p = out['benchmarks'][bench]['primary']
        print(name, 'C - R1', round(p['delta'], 3), [round(x, 3) for x in p['ci']], 'share <=', p['margin'],
              p['share_le_margin'])
    print('verdicts', {k: v['passes'] for k, v in out['verdicts'].items()}, 'labels read', out['labels_read'])


if __name__ == '__main__':
    main()
