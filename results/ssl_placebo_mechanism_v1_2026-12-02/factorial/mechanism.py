"""Follow-up to factorial.py (DEV ONLY). Same guards, same code path, same bootstrap draws.

1. 2x2 (content X in {orig, real}) x (weights W in {SynCal, real-table refit}): main effects (average of the two simple
   effects) and the interaction, with paired percentile CIs from the shared 2,000 group-bootstrap draws.
2. The same 2x2 with the partition held at SynCal's (fixed-partition L-SML) instead of W.
3. Noise reference for the content effect: the real-table content effect at fixed W / fixed partition versus the
   distribution over the 10 noise contents (the noise draws are a null for 'any change to the three columns').
4. Step-0 diagnostics (association only): share of first flags at step 0 (label-free), the step-0 minus later-step mean
   of each block's contribution to the score (label-free), and exact hits split by gold first-error step 0 vs >= 1
   (uses dev labels).

Run:  .venv/bin/python -B results/ssl_placebo_mechanism_v1_2026-12-02/factorial/mechanism.py
"""
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('factorial_main', HERE / 'factorial.py')
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
G, Pos, L, RA = F.G, F.Pos, F.L, F.RA


def ci(arr):
    return dict(delta=float(arr[0]), ci=L.ci(arr))


def run(bench, transform, perms):
    B = F.Bench(bench, transform)
    M = B.metric
    X, _ = F.make_variants(B, perms)
    names = ['orig', 'real', 'zero'] + [f'noise{s}_{t}' for s in range(5) for t in ('zero', 'real')]
    fits = {n: F.fit_free(X[n], B.act, B.off) for n in names}
    B.s1_orig = fits['orig'].s1
    np.testing.assert_allclose(fits['orig'].w2, B.z['weights2'], atol=1e-10, rtol=0)
    Psyn = fits['orig'].groups
    fixed = {n: F.fit_fixed(fits[n], Psyn) for n in names}
    np.testing.assert_allclose(fixed['orig'].w2, fits['orig'].w2, atol=1e-9, rtol=0)
    boot = {}
    preds = {}
    scores = {}

    def add(label, x2, w):
        out, flags, s = B.cell(x2, w, label)
        boot[label] = B.cache[label]['_boot'][M]
        preds[label] = L.pb_predict(flags, B.off)
        scores[label] = s
        return out

    cells = {}
    for xn in names:
        cells[f'X={xn}|W=syncal'] = add(f'X={xn}|W=syncal', fits[xn].x2, fits['orig'].w2)
        cells[f'X={xn}|W=real'] = add(f'X={xn}|W=real', fits[xn].x2, fits['real'].w2)
        cells[f'X={xn}|refit_under_P_syncal'] = add(f'X={xn}|Psyn', fixed[xn].x2, fixed[xn].w2)
        cells[f'X={xn}|own_refit'] = add(f'X={xn}|own', fits[xn].x2, fits[xn].w2)
    cells['X=orig|real_partition_refit'] = add('X=orig|Preal', fits['orig'].x2, F.fit_fixed(fits['orig'], fits['real'].groups).w2)
    syn = B.syn_score[0]['_boot'][M]
    a, b_, c, d = (boot[k] for k in ('X=orig|W=syncal', 'X=orig|W=real', 'X=real|W=syncal', 'X=real|W=real'))
    two = dict(content_main=ci(((c - a) + (d - b_)) / 2), weights_main=ci(((b_ - a) + (d - c)) / 2),
               interaction=ci(d - b_ - c + a), total=ci(d - syn),
               content_at_syncal_W=ci(c - a), weights_at_orig_content=ci(b_ - a))
    # partition design: content effect at SynCal's partition, then partition switch given the real content
    pa, pc, pd = boot['X=orig|Psyn'], boot['X=real|Psyn'], boot['X=real|own']
    pb = boot['X=orig|Preal']
    part = dict(content_at_P_syncal=ci(pc - pa), partition_switch_given_real_content=ci(pd - pc),
                partition_switch_given_orig_content=ci(pb - pa), interaction=ci(pd - pb - pc + pa))
    # noise null for the content effect
    noise = [n for n in names if n.startswith('noise')]
    null = {}
    for design, key in (('fixed SynCal W', 'W=syncal'), ('fixed real W', 'W=real'), ('refit under P_syncal', 'Psyn'),
                        ('free refit', 'own')):
        vals = np.array([boot[f'X={n}|{key}'][0] - syn[0] for n in noise])
        real_v = boot[f'X=real|{key}'][0] - syn[0]
        zero_v = boot[f'X=zero|{key}'][0] - syn[0]
        null[design] = dict(real=float(real_v), zero_table=float(zero_v), noise_mean=float(vals.mean()),
                            noise_sd=float(vals.std(ddof=1)), noise_min=float(vals.min()), noise_max=float(vals.max()),
                            noise_n_ge_real=int((vals >= real_v - 1e-12).sum()), n_noise=len(vals),
                            real_minus_noise_mean=ci(boot[f'X=real|{key}'] -
                                                     np.mean([boot[f'X={n}|{key}'] for n in noise], 0)))
    # step-0 diagnostics
    pos = B.pool.pos
    step0 = pos == 0
    diag = {}
    for label in ('X=orig|W=syncal', 'X=orig|W=real', 'X=real|W=syncal', 'X=real|W=real', 'X=orig|W=syncal',
                  'X=noise0_zero|own', 'X=noise2_zero|own', 'X=zero|own'):
        pr = preds[label]
        row = dict(first_flag_at_step0_share_of_opened=float(np.mean(pr[pr >= 0] == 0)),
                   opened=int((pr >= 0).sum()))
        if bench == 'processbench':
            lab = B.data.lab
            e0, e1 = lab == 0, lab >= 1
            row.update(exact_gold0=int((e0 & (pr == 0)).sum()), exact_gold_ge1=int((e1 & (pr == lab)).sum()),
                       early_flag_at0_on_gold_ge1=int((e1 & (pr == 0)).sum()),
                       clean_opened_at0=int(((lab < 0) & (pr == 0)).sum()))
        diag[label] = row
    if bench == 'processbench':
        diag['_gold'] = dict(n_error=int((B.data.lab >= 0).sum()), n_gold_step0=int((B.data.lab == 0).sum()),
                             n_clean=int((B.data.lab < 0).sum()))
    contrib = {}
    for xn in ('orig', 'real', 'noise0_zero'):
        for wn, w in (('syncal', fits['orig'].w2), ('real', fits['real'].w2)):
            row = {}
            for bname, idx in F.BLOCKS.items():
                v = fits[xn].x2[:, idx] @ w[idx]
                row[bname] = float(v[step0].mean() - v[~step0].mean())
            contrib[f'X={xn}|W={wn}'] = row
    return dict(two_by_two=two, partition_design=part, noise_null=null, step0=diag,
                step0_minus_later_block_contribution=contrib,
                cells={k: dict(metric=v['metric'], vs_syncal=v['vs_syncal']) for k, v in cells.items()})


def main():
    placebo = json.loads((F.RC / 'part2_placebo.json').read_text())
    perms = [np.array(p) for p in placebo['perms']]
    out = dict(scope='DEV ONLY; label-using diagnostics; see factorial.py for parity', benchmarks={})
    F.TMP.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=F.TMP, prefix='mech-') as tmp:
        _, transform = Pos.load_transforms(F.BUNDLE / 'code.zip', Path(tmp))
        for bench in ('processbench', 'prmbench'):
            out['benchmarks'][bench] = run(bench, transform, perms)
            r = out['benchmarks'][bench]
            print(bench, json.dumps(dict(two_by_two=r['two_by_two'], partition_design=r['partition_design']), indent=0)[:3000])
            print(bench, 'noise null', json.dumps(r['noise_null'], indent=0)[:3000])
            print(bench, 'step0', json.dumps(r['step0'], indent=0))
            print(bench, 'contrib', json.dumps(r['step0_minus_later_block_contribution'], indent=0))
    (HERE / 'MECHANISM_RESULT.json').write_text(json.dumps(F.jsonable(out), indent=1, allow_nan=False) + '\n')
    print('wrote', HERE / 'MECHANISM_RESULT.json')


if __name__ == '__main__':
    main()
