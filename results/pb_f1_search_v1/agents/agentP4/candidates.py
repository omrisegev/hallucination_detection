"""LABEL-FREE: compute the three candidate variants (nested) and save their real dev flags BEFORE any label is read.
  V1 BAG       : Rule C's pseudo-benchmark unchanged; tau = median over B group-bootstrap draws (parent question group)
                 of the pseudo-argmax tau (each draw re-derives its own reference grid, as agentS2/supp.py).
  V2 BAG+LEN   : V1 + pair weights that match the prefix-length distribution to the real dev #steps distribution
                 (5 strata = real-n quintile edges, searchsorted 'left'); w = real share / pair share of the stratum.
  V3 BAG+LEN+OS: V2 + the pseudo-metric mirrors the official metric's units: PB -> length strata matched WITHIN each
                 PB subset (official F1 averages subsets); PRMBench -> PRMScore on pseudo-wrong prefixes only
                 (official PRMScore pool excludes clean answers), length weights as V2.
No label is read here."""
import sys, json, time, hashlib, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP4')
import design as DG
from explore2 import strata, len_weights
from explore3 import sub_len_weights
B_DRAWS, SEED = 500, 20261122


def boot_mult(groups, rng):
    u, gi = np.unique(groups, return_inverse=True)
    return np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[gi]


def variant_spec(bench, Z, name):
    k = Z['k']; plen = k + 1; allm = np.ones(len(k), bool)
    if name == 'V1':
        return dict(w=None, metric='official')
    if name == 'V2':
        return dict(w=len_weights(Z, plen, allm)[0], metric='official')
    if name == 'V3':
        if bench == 'processbench':
            return dict(w=sub_len_weights(Z, plen, allm), metric='official')
        return dict(w=len_weights(Z, plen, allm)[0], metric='prm_wrong_only')
    raise ValueError(name)


def bagged(bench, Z, spec):
    rng = np.random.default_rng(SEED); ts, bs = [], []
    for _ in range(B_DRAWS):
        r = DG.choose(bench, Z, 'k', None, spec['w'], spec['metric'], mult=boot_mult(Z['group'], rng))
        ts.append(r['tau']); bs.append(r['beta'])
    ts = np.array(ts)
    return float(np.median(ts)), ts, np.array(bs)


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        Z = DG.load(bench); out = {}; flags = {}
        for name in ('V1', 'V2', 'V3'):
            spec = variant_spec(bench, Z, name)
            point = DG.choose(bench, Z, 'k', None, spec['w'], spec['metric'])
            tau, ts, bs = bagged(bench, Z, spec)
            fl = Z['real_f0'] & (Z['real_sg'] > tau); flags[name] = fl
            ess = None if spec['w'] is None else float(spec['w'].sum() ** 2 / (spec['w'] ** 2).sum())
            out[name] = dict(tau=tau, point_tau_unbagged=point['tau'], point_beta_unbagged=point['beta'], ess=ess,
                             tau_boot_q=np.quantile(ts, [.025, .25, .5, .75, .975]).tolist(), beta_boot_median=float(np.median(bs)),
                             metric=spec['metric'], **DG.real_stats(Z, tau),
                             flags_sha16=hashlib.sha256(np.packbits(fl).tobytes()).hexdigest()[:16])
            print(bench, name, json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in out[name].items()}), f'{time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(f'{DG.WS}/agentP4/out/RULES_{bench}.npz', uids=Z['real_uids'], **{f'flags{n}': f for n, f in flags.items()},
                            taus=np.array([out[n]['tau'] for n in ('V1', 'V2', 'V3')]))
        R[bench] = out
    json.dump(R, open(f'{DG.WS}/agentP4/out/CANDIDATES_LABELFREE.json', 'w'), indent=1)
    print(f'{time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
