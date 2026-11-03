"""cat34_spectral_v1, as frozen in PROTOCOL.json.   python run.py  -> RESULTS.json, run.log"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'auto18_spectral_v1'))
import run as R  # noqa: E402  (auto18_spectral_v1)
RC, M, S1, K, S8, E = R.RC, R.M, R.S1, R.K, R.S8, R.E
BUNDLE = Path('/Users/osegev/Desktop/hd_collection_data/auto_raw_plus_z_bundle/inputs')
REF18 = json.loads((HERE.parent / 'auto18_spectral_v1/RESULTS.json').read_text())


def group_count(V, g, anchor_view, rank, off):
    groups = np.unique(g[g >= 0])
    if len(groups) < 3:
        return None, dict(failed=True, n_groups=int(len(groups)))
    VG = np.column_stack([np.where(V[:, g == q].mean(1) > 0, 1., -1.) for q in groups])
    p, prev = R.spectral(VG, int(np.flatnonzero(groups == g[anchor_view])[0]))
    k = np.maximum(1, np.rint(np.add.reduceat(p, off[:-1]))).astype(int)
    return E.topk_flags(rank, off, k), dict(failed=False, n_groups=int(len(groups)), prevalence=prev)


def gap_vote(c, x, s):
    return np.where(S8.gap_flags(c, -x if np.corrcoef(x, s)[0, 1] < 0 else x), 1., -1.)


def run(prm):
    bench = 'prmbench'; c = E.load(bench, prm); off = c.off
    _, ans_eval = K.eval_rows(c, bench)
    I = np.load(BUNDLE / f'INPUTS_{prm}.npz')
    assert list(I['row_ids'].astype(str)) == list(c.ids) and np.array_equal(I['offsets'], off)
    X34 = I['X34'].astype(float); names = [str(n) for n in I['names34']]
    Z = E.channels(c, 'N16'); zp = E.answer_z(c.arms[K.prm_arm(c)], off)
    A = np.load(RC.DATA / f'ABL5_SCORES_{prm}.npz'); raw = 1. - A['reward']
    rawvote = np.where(raw > .5, 1., -1.)
    s_auto, _ = S8.auto(Z, zp)
    S1.gate(f'{prm} AUTO', S8.point(c, S8.stats(c, s_auto, ans_eval))['gap_prmscore'], S1.S8_REF[(bench, prm)]['gap_prmscore'])
    # AUTO18 + SPEC18G, exactly as auto18_spectral_v1
    X18 = np.column_stack([zp, (raw - raw.mean()) / raw.std(), Z])
    s18, d18 = S8.fit(X18, anchor=zp); g18 = np.asarray(d18['c'], int)
    V18 = np.column_stack([gap_vote(c, X18[:, 0], s18) if j == 0 else rawvote if j == 1 else
                           np.where(S8.gap_flags(c, -X18[:, j] if np.corrcoef(X18[:, j], s18)[0, 1] < 0 else X18[:, j]), 1., -1.)
                           for j in range(18)])
    V18[:, 0] = np.where(S8.gap_flags(c, zp), 1., -1.)                  # zp is the anchor: never flipped (as auto18)
    F18G, i18 = group_count(V18, g18, 0, s18, off)
    # CAT34
    s34, d34 = S8.fit(X34, anchor=X34[:, 0]); g34 = np.asarray(d34['c'], int)
    V34 = np.empty_like(X34)
    for j in range(17):
        V34[:, j] = np.where(S8.gap_flags(c, X34[:, 0]), 1., -1.) if j == 0 else gap_vote(c, X34[:, j], s34)
    for j in range(17, 34):
        if j == 17:
            V34[:, j] = rawvote; continue
        x = -X34[:, j] if np.corrcoef(X34[:, j], s34)[0, 1] < 0 else X34[:, j]
        B = int((V34[:, j - 17] > 0).sum()); thr = np.sort(x)[::-1][B - 1]
        V34[:, j] = np.where(x >= thr, 1., -1.)
    F34G, i34 = group_count(V34, g34, 0, s34, off)

    keep = c.keep.astype(bool); err = c.err.astype(bool); ka = c.keep[off[:-1]].astype(bool) & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); n_err = int(tk[ka].sum())

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, None); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    arms = {'AUTO+GAP': (s_auto, S8.gap_flags(c, s_auto)), 'AUTO18+GAP': (s18, S8.gap_flags(c, s18)),
            'AUTO18+SPEC18G': (s18, F18G), 'CAT34+GAP': (s34, S8.gap_flags(c, s34)), 'CAT34+SPEC34G': (s34, F34G)}
    arms = {a: v for a, v in arms.items() if v[1] is not None}
    stt = {a: st(*v) for a, v in arms.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    ks = np.repeat(ka, np.diff(off)) & keep
    has_err = tk[ka] > 0
    out = {}
    for a, (s, f) in arms.items():
        kf = np.add.reduceat((f & keep).astype(int), off[:-1])
        amax = np.maximum.reduceat(s, off[:-1])[ka]
        out[a] = dict(**S8.point(c, stt[a]), flags_over_errors=float(kf[ka].sum() / n_err),
                      pooled_auc=float(roc_auc_score(err[ks], s[ks])), answer_auc=float(roc_auc_score(has_err, amax)))
        for b in ('AUTO+GAP', 'AUTO18+SPEC18G', 'CAT34+GAP'):
            if a != b and b in stt:
                out[a][f'minus_{b}'] = S8.boot(c, stt[a], stt[b], Wa)
    if 'AUTO18+SPEC18G' in out:
        S1.gate(f'{prm} AUTO18+SPEC18G', out['AUTO18+SPEC18G']['gap_prmscore'], REF18[f'prmbench|{prm}']['SPEC18G']['gap_prmscore'])
    pairs = int(sum(g34[j] == g34[j + 17] for j in range(17)))
    out['_info'] = dict(SPEC18G=i18, SPEC34G=i34, cat34_K=int(d34['K']), cat34_groups=g34.tolist(), names34=names,
                        raw_z_pairs_same_group=pairs, n_errors=n_err)
    return out


def main():
    res = {}
    for p in M.PRMS:
        t = time.time(); r = res[p] = run(p)
        print(p, f'{time.time() - t:.0f}s', {k: v for k, v in r['_info'].items() if k not in ('names34', 'cat34_groups')}, 'groups', r['_info']['cat34_groups'])
        for a, o in r.items():
            if a == '_info':
                continue
            print(f"   {a:15s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} pooled {o['pooled_auc']:.3f} ansAUC {o['answer_auc']:.3f} fl/err {o['flags_over_errors']:.2f}"
                  + ''.join(f"  -{k[6:]} {o[k]['official']['delta']:+.2f}{np.round(o[k]['official']['ci'], 2)}" for k in o if k.startswith('minus_')), flush=True)
    n = lambda a, b: sum(1 for p in M.PRMS if a in res[p] and f'minus_{b}' in res[p][a] and res[p][a][f'minus_{b}']['official']['ci'][0] > 0)
    res['readings'] = dict(L1=n('CAT34+GAP', 'AUTO+GAP'), L2=n('CAT34+SPEC34G', 'AUTO18+SPEC18G'), L3=n('CAT34+SPEC34G', 'AUTO+GAP'))
    res['readings']['met'] = {k: v >= 3 for k, v in list(res['readings'].items())}
    res['readings']['recipe'] = 'CAT34 + spectral group count' if res['readings']['met']['L2'] else 'AUTO18 + spectral group count'
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['readings']))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')
