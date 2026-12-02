"""Red team B, part 2: transfer/parity checks, per-subset opening budget, PRMB out-of-range annotations,
pool-matched PRMB sensitivity and per-subset bootstrap. Independent numpy code."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path('/Users/osegev/Desktop/hallucination_detection')
EXP = ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01'
SPLIT = json.loads((ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/SPLIT.json').read_text())
GOLD = {r['uid']: r for r in json.loads((ROOT / 'results/prm_boost_processbench_v1/local/processbench_gold.json').read_text())}
PLAB = {r['idx']: r for r in json.loads((ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/prmbench_C_labels.json').read_text())}
FREEZE = json.loads((EXP / 'FREEZE.json').read_text())
SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')
SEED, DRAWS = 20261118, 2000


def npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def first(flags, off):
    out = np.full(len(off) - 1, -1)
    for j in range(len(off) - 1):
        f = np.flatnonzero(flags[off[j]:off[j + 1]])
        if f.size:
            out[j] = f[0]
    return out


def prmscore(err, flags, pool):
    yv, pv = ~err, ~flags
    tp = np.sum(yv & pv & pool); fp = np.sum(~yv & pv & pool); tn = np.sum(~yv & ~pv & pool); fn = np.sum(yv & ~pv & pool)
    return 50 * (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn))


def ansmax(gap, score, off):
    return np.array([score[a:b][gap[a:b]].max() for a, b in zip(off[:-1], off[1:])])


for bench, short in (('processbench', 'processbench'), ('prmbench', 'prmbench')):
    print('=' * 20, bench)
    T = npz(EXP / f'FROZEN_{short}_test.npz')
    H = npz(ROOT / 'results/ssl_step_threshold_v1/out' / ('PHASE1_TEST_FLAGS.npz' if bench == 'processbench' else 'PRMB_PHASE1_TEST_FLAGS.npz'))
    off, gap = T['off'], T['gap'].astype(bool)
    info = FREEZE['benchmarks'][bench]['sides']['test']
    # parity with the archived SynCal test arrays
    print('gap == archived f0', bool(np.array_equal(gap, H['f0'].astype(bool))),
          '| syncal_frozen == archived flagsC', bool(np.array_equal(T['syncal_frozen'], H['flagsC'])),
          '| max|score_original - sgT|', float(np.abs(T['score_original'] - H['sgT']).max()))
    tau0 = info['thresholds']['syncal_frozen']
    print('syncal_frozen == gap & (score_original > tau)', bool(np.array_equal(T['syncal_frozen'], gap & (T['score_original'] > tau0))))
    print('answers with no GAP candidate', int(sum(not gap[a:b].any() for a, b in zip(off[:-1], off[1:]))))
    for arm, score in (('corrected_global', 'score_corrected'), ('corrected_global_mean', 'score_mean')):
        tau = info['thresholds'][arm]
        same = np.array_equal(T[arm], gap & (T[score] > tau))
        vals = ansmax(gap, T[score], off) if bench == 'processbench' else T[score][gap]
        o = np.sort(vals)[::-1]; k = info['k']
        mid = (o[k - 1] + o[k]) / 2
        print(f'{arm}: flags == gap & (score > frozen tau) {same}; recomputed midpoint {mid!r} vs frozen {tau!r}; '
              f'k-th {o[k-1]:.6f} (k+1)-th {o[k]:.6f} gap {o[k-1]-o[k]:.2e}; units >tau {int((vals > tau).sum())}')
        print('   flags outside GAP', int((T[arm] & ~gap).sum()))
    if bench == 'processbench':
        uids = T['uids'].astype(str)
        sub = np.array([GOLD[u]['subset'] for u in uids]); lab = np.array([GOLD[u]['label'] for u in uids])
        err = lab >= 0
        P = {a: first(T[a].astype(bool), off) for a in ('syncal_frozen', 'corrected_global', 'corrected_global_mean')}
        for a, p in P.items():
            print(f'{a} opened per subset:', {s: int(((sub == s) & (p >= 0)).sum()) for s in SUBSETS},
                  ' opened error / clean:', int((err & (p >= 0)).sum()), int((~err & (p >= 0)).sum()))
        # per-subset bootstrap of the F1 delta (group resampling over all 1,419 groups, subset F1 only)
        groups = np.array([SPLIT['processbench'][u][0] for u in uids])
        u, gi = np.unique(groups, return_inverse=True); G = len(u)
        rng = np.random.default_rng(SEED)
        W = np.vstack([np.ones(G)] + [np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(DRAWS)]).astype(float)

        def f1s(p, s):
            e = (sub == s) & err; c = (sub == s) & ~err
            he = np.bincount(gi[e], (p[e] == lab[e]).astype(float), G); ne = np.bincount(gi[e], None, G)
            hc = np.bincount(gi[c], (p[c] == -1).astype(float), G); nc = np.bincount(gi[c], None, G)
            ea = 100 * (W @ he) / np.maximum(W @ ne, 1); ca = 100 * (W @ hc) / np.maximum(W @ nc, 1)
            return np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-12), 0)
        for a, b in (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean')):
            for s in SUBSETS:
                d = f1s(P[a], s) - f1s(P[b], s)
                print(f'  {a}-{b} {s}: {d[0]:+.3f} CI [{np.percentile(d[1:], 2.5):+.2f}, {np.percentile(d[1:], 97.5):+.2f}]  groups in subset {len(set(gi[sub == s]))}')
        # contribution of each subset to the headline delta
        d_all = sum(f1s(P['corrected_global'], s) - f1s(P['syncal_frozen'], s) for s in SUBSETS) / 4
        print('  headline recomputed', round(float(d_all[0]), 4), 'CI', [round(float(np.percentile(d_all[1:], q)), 3) for q in (2.5, 97.5)])
        d3 = sum(f1s(P['corrected_global'], s) - f1s(P['syncal_frozen'], s) for s in SUBSETS[1:]) / 3
        print('  mean over math/olympiad/omnimath only', round(float(d3[0]), 4), 'CI', [round(float(np.percentile(d3[1:], q)), 3) for q in (2.5, 97.5)])
    else:
        uids = T['uids'].astype(str)
        cls = np.array([PLAB[u]['classification'] for u in uids])
        rep = np.repeat(np.arange(len(uids)), np.diff(off))
        pool = cls[rep] != 'correct'
        err = np.zeros(off[-1], bool)
        oor = Counter(); oor_ans = Counter(); zero_after = Counter(); empty_list = Counter()
        for j, u in enumerate(uids):
            n = off[j + 1] - off[j]; es = PLAB[u]['error_steps']
            err[off[j]:off[j + 1]] = np.isin(np.arange(1, n + 1), es)
            bad = [e for e in es if not (1 <= e <= n)]
            if bad:
                oor[cls[j]] += len(bad); oor_ans[cls[j]] += 1
                if not err[off[j]:off[j + 1]].any():
                    zero_after[cls[j]] += 1
            if len(es) == 0:
                empty_list[cls[j]] += 1
        print('out-of-range error_steps by class', dict(oor), 'answers', dict(oor_ans), 'sum', sum(oor.values()), sum(oor_ans.values()))
        print('answers left with no in-range error step because of it', dict(zero_after))
        print('non-correct answers with empty error_steps', {k: v for k, v in empty_list.items() if k != 'correct'},
              "| 'correct' with empty list", empty_list.get('correct', 0))
        # pool-matched sensitivity: re-threshold each arm on its own score so that the PRMScore pool has syncal's count
        k_pool = int((T['syncal_frozen'] & pool).sum())
        print('syncal flagged pool steps', k_pool)
        for arm, score in (('corrected_global', 'score_corrected'), ('corrected_global_mean', 'score_mean')):
            v = np.sort(T[score][gap & pool])[::-1]
            tau = (v[k_pool - 1] + v[k_pool]) / 2
            f = gap & (T[score] > tau)
            print(f'  {arm} at pool-matched count ({int((f & pool).sum())}): PRMScore {prmscore(err, f, pool):.4f} '
                  f'(frozen {prmscore(err, T[arm].astype(bool), pool):.4f}; syncal {prmscore(err, T["syncal_frozen"].astype(bool), pool):.4f})')
        # PRMScore by count of error steps per answer type: share of flags on the first error vs later errors
        for a in ('syncal_frozen', 'corrected_global'):
            f = T[a].astype(bool)
            print(f'  {a}: TPR_err {100 * (f & err & pool).sum() / (err & pool).sum():.3f} FPR_valid {100 * (f & ~err & pool).sum() / (~err & pool).sum():.3f}')
