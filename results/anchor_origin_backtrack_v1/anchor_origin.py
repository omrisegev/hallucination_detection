"""Anchor vs origin on ProcessBench (step 1: lag analysis; step 2: pre-registered backtrack, see PREREG.md).
Usage: python anchor_origin.py <hd_collection_data dir> [step1|step2]
Scores: stored TELE_N16 (label-free), PRM-7B / PRM-72B (logit(1-reward)). Population: PB dev wrong answers (SPLIT.json)."""
import json, sys, math
from pathlib import Path
import numpy as np

UP = Path(sys.argv[1]); MODE = sys.argv[2] if len(sys.argv) > 2 else 'step1'
OUT = Path(__file__).resolve().parent
NB = 2000; SEED = 20261219; CAP = 30


def logit_risk(rew):
    p = np.clip(1 - rew, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def load():
    G = {g['uid']: g for g in json.load(open(UP / 'crop_ares_v1/gold/processbench.json'))}
    SP = json.load(open(UP / 'ssl_one_experiment_v1/inputs/SPLIT.json'))['processbench']
    sc = {}
    for prm, name in (('qwen_prm', 'PRM-7B'), ('qwen_prm_72b', 'PRM-72B')):
        S = np.load(UP / f'crop_ares_v1/scores/SCORES_sa_{prm}_processbench.npz')
        uids = S['uids'].astype(str); lens = S['nonempty_lengths'].astype(int); ne = S['nonempty'].astype(bool)
        assert ne.all()  # PB: no empty steps
        sc[name] = S['score__PRM'].astype(float)
        if prm == 'qwen_prm': sc['TELE'] = S['score__TELE_N16'].astype(float); U, L = uids, lens
        else: assert (uids == U).all() and (lens == L).all()
    off = np.r_[0, np.cumsum(L)]
    corr = [np.asarray(G[u]['correct'], bool) for u in U]
    assert all(len(c) == l for c, l in zip(corr, L))
    side = np.array([SP[u][1] for u in U]); grp = np.array([SP[u][0] for u in U])
    return dict(uids=U, off=off, corr=corr, side=side, grp=grp, scores=sc)


def gap_first(s):
    m = len(s)
    if m == 1: return 0
    o = np.argsort(-s, kind='stable'); v = s[o]
    km = min(math.ceil(m / 2), m - 1)
    K = 1 + int(np.argmax(v[:-1][:km] - v[1:][:km]))
    return int(o[:K].min())


def detrend_stats(s, off):
    pos = np.concatenate([np.minimum(np.arange(b - a), CAP) for a, b in zip(off[:-1], off[1:])])
    mu = np.array([s[pos == p].mean() for p in range(CAP + 1)]); sd = np.array([s[pos == p].std() for p in range(CAP + 1)])
    sd = np.where(sd > 1e-12, sd, 1.0); return (s - mu[pos]) / sd[pos]


def backtrack(r, a):
    b = a
    while b >= 1 and r[b - 1] > 0: b -= 1
    return b


def readouts(D, name):
    s_all = D['scores'][name]; off = D['off']
    r_all = detrend_stats(s_all, off)
    R = {}
    for i, (a0, b0) in enumerate(zip(off[:-1], off[1:])):
        s = s_all[a0:b0]; r = r_all[a0:b0]
        am = int(np.argmax(s)); gf = gap_first(s)
        R[i] = dict(argmax=am, gap=gf, bt_gap=backtrack(r, gf), bt_argmax=backtrack(r, am), n=b0 - a0)
    return R


def boot_idx(grp, idx, rng):
    g = grp[idx]; ug, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(ug))]
    for _ in range(NB):
        pick = rng.integers(0, len(ug), len(ug))
        yield np.concatenate([members[j] for j in pick])


def main():
    D = load()
    wrong = [i for i, c in enumerate(D['corr']) if (~c).any()]
    k = {i: int(np.argmax(~D['corr'][i])) for i in wrong}
    pops = {'dev': np.array([i for i in wrong if D['side'][i] == 'dev']), 'full': np.array(wrong)}
    readers = ['argmax', 'gap'] + (['bt_gap', 'bt_argmax'] if MODE == 'step2' else [])
    res = {'mode': MODE, 'n_wrong': {p: int(len(v)) for p, v in pops.items()}}
    lag_rows = {}
    for name in ('TELE', 'PRM-7B', 'PRM-72B'):
        R = readouts(D, name)
        for pop, idx in pops.items():
            K = np.array([k[i] for i in idx]); N = np.array([R[i]['n'] for i in idx])
            cell = {}
            for rd in readers:
                P = np.array([R[i][rd] for i in idx]); lag = P - K
                lag_rows[(name, pop, rd)] = lag
                hits = {f'tol{t}': ((lag >= 0) & (lag <= t)).astype(float) for t in range(4)}
                # chance: uniform step choice, same tolerance window (clipped at answer end)
                ch = {f'tol{t}': np.mean([min(t + 1, n - kk) / n for kk, n in zip(K, N)]) for t in range(4)}
                rng = np.random.default_rng(SEED)
                ci = {}
                for t, h in hits.items():
                    bs = [h[b].mean() for b in boot_idx(D['grp'], idx, rng)]
                    ci[t] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                miss = lag != 0
                cell[rd] = dict(hit={t: float(h.mean()) for t, h in hits.items()}, ci=ci, chance=ch,
                                before=float((lag < 0).mean()), at=float((lag == 0).mean()), after=float((lag > 0).mean()),
                                miss_after_share=float((lag[miss] > 0).mean()),
                                lag_after_quant={q: float(np.percentile(lag[lag > 0], q)) for q in (25, 50, 75, 90)},
                                lag_hist={int(v): int((np.clip(lag, -6, 10) == v).sum()) for v in range(-6, 11)},
                                late_within3_of_late=float(((lag >= 1) & (lag <= 3)).sum() / max(1, (lag >= 1).sum())))
            if MODE == 'step2' and pop in pops:
                rng = np.random.default_rng(SEED)
                for base, new in (('gap', 'bt_gap'), ('argmax', 'bt_argmax')):
                    d = (lag_rows[(name, pop, new)] == 0).astype(float) - (lag_rows[(name, pop, base)] == 0).astype(float)
                    bs = [d[b].mean() for b in boot_idx(D['grp'], idx, rng)]
                    cell[f'diff_{new}_minus_{base}'] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res[f'{name}|{pop}'] = cell
            print(name, pop, {rd: (round(cell[rd]['hit']['tol0'], 3), round(cell[rd]['hit']['tol1'], 3), round(cell[rd]['hit']['tol2'], 3),
                                   round(cell[rd]['hit']['tol3'], 3), 'b/a/a', round(cell[rd]['before'], 2), round(cell[rd]['at'], 2), round(cell[rd]['after'], 2))
                              for rd in readers}, flush=True)
            if MODE == 'step2':
                print('   diffs', {kk: [round(x, 3) for x in v] for kk, v in cell.items() if kk.startswith('diff')})
    (OUT / f'RESULTS_{MODE}.json').write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / f'LAGS_{MODE}.npz', **{f'{a}|{b}|{c}': v for (a, b, c), v in lag_rows.items()})


if __name__ == '__main__':
    main()
