"""raw17_only_v1, as frozen in PROTOCOL.json.   python run.py  -> RESULTS.json, run.log"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
import importlib.util


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod


R = _load('auto18_run', HERE.parent / 'auto18_spectral_v1/run.py')
sys.modules['run'] = R                                          # cat34's `import run` must resolve to auto18's run.py
C = _load('cat34_run', HERE.parent / 'cat34_spectral_v1/run.py')
RC, SC, M, S1, K, S8, E = R.RC, R.SC, R.M, R.S1, R.K, R.S8, R.E
REFC = json.loads((HERE.parent / 'cat34_spectral_v1/RESULTS.json').read_text())


def spec(V, anchor, rank, off, err, keep):
    sp = M.spectral_binary(V, anchor=anchor); prev = float(sp['prevalence'])
    p = SC.posterior(V, sp['psi'], sp['eta'], prev)
    k = np.maximum(1, np.rint(np.add.reduceat(p, off[:-1]))).astype(int)
    pos = V > 0; e, kk = err[keep], pos[keep]
    true_psi = kk[e].mean(0); true_eta = (~kk[~e]).mean(0)
    return E.topk_flags(rank, off, k), dict(prevalence=prev, psi=np.asarray(sp['psi']).tolist(), eta=np.asarray(sp['eta']).tolist(),
                                             true_psi=true_psi.tolist(), true_eta=true_eta.tolist(),
                                             mae_psi=float(np.abs(sp['psi'] - true_psi).mean()), mae_eta=float(np.abs(sp['eta'] - true_eta).mean()))


def run(prm):
    bench = 'prmbench'; c = E.load(bench, prm); off = c.off
    _, ans_eval = K.eval_rows(c, bench)
    I = np.load(C.BUNDLE / f'INPUTS_{prm}.npz')
    assert list(I['row_ids'].astype(str)) == list(c.ids) and np.array_equal(I['offsets'], off)
    Xr = I['X34'][:, 17:].astype(float); names = [str(n) for n in I['names34'][17:]]
    keep = c.keep.astype(bool); err = c.err.astype(bool)
    Z = E.channels(c, 'N16'); zp = E.answer_z(c.arms[K.prm_arm(c)], off)
    raw = 1. - np.load(RC.DATA / f'ABL5_SCORES_{prm}.npz')['reward']; rawvote = np.where(raw > .5, 1., -1.)
    s_auto, _ = S8.auto(Z, zp)
    S1.gate(f'{prm} AUTO', S8.point(c, S8.stats(c, s_auto, ans_eval))['gap_prmscore'], S1.S8_REF[(bench, prm)]['gap_prmscore'])
    # RECIPE (AUTO18 + spectral group count), as cat34_spectral_v1
    X18 = np.column_stack([zp, (raw - raw.mean()) / raw.std(), Z])
    s18, d18 = S8.fit(X18, anchor=zp); g18 = np.asarray(d18['c'], int)
    V18 = np.column_stack([np.where(S8.gap_flags(c, zp), 1., -1.), rawvote] +
                          [C.gap_vote(c, X18[:, j], s18) for j in range(2, 18)])
    F_rec, _ = C.group_count(V18, g18, 0, s18, off)
    # RAW17: nothing answer-z-scored
    sr, dr = S8.fit(Xr, anchor=Xr[:, 0]); gr = np.asarray(dr['c'], int)
    B = int((rawvote > 0).sum()); Vr = np.empty_like(Xr); Vr[:, 0] = rawvote
    for j in range(1, 17):
        x = -Xr[:, j] if np.corrcoef(Xr[:, j], sr)[0, 1] < 0 else Xr[:, j]
        Vr[:, j] = np.where(x >= np.sort(x)[::-1][B - 1], 1., -1.)
    F17, e17 = spec(Vr, 0, sr, off, err, keep)
    groups = np.unique(gr[gr >= 0])
    if len(groups) >= 3:
        VG = np.column_stack([np.where(Vr[:, gr == q].mean(1) > 0, 1., -1.) for q in groups])
        F17G, e17G = spec(VG, int(np.flatnonzero(groups == gr[0])[0]), sr, off, err, keep)
    else:
        F17G, e17G = None, dict(failed=True)
    # recipe's own estimate diagnostics (for comparison of the estimate)
    gq = np.unique(g18[g18 >= 0]); VG18 = np.column_stack([np.where(V18[:, g18 == q].mean(1) > 0, 1., -1.) for q in gq])
    _, erec = spec(VG18, int(np.flatnonzero(gq == g18[0])[0]), s18, off, err, keep)

    ka = c.keep[off[:-1]].astype(bool) & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); n_err = int(tk[ka].sum())

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, None); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    arms = {'AUTO+GAP': (s_auto, S8.gap_flags(c, s_auto)), 'RECIPE': (s18, F_rec), 'RAW17+GAP': (sr, S8.gap_flags(c, sr)),
            'RAW17+SPEC17': (sr, F17), 'RAW17+SPEC17G': (sr, F17G)}
    arms = {a: v for a, v in arms.items() if v[1] is not None}
    stt = {a: st(*v) for a, v in arms.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    ks = np.repeat(ka, np.diff(off)) & keep; has_err = tk[ka] > 0
    out = {}
    for a, (s, f) in arms.items():
        kf = np.add.reduceat((f & keep).astype(int), off[:-1])
        out[a] = dict(**S8.point(c, stt[a]), flags_over_errors=float(kf[ka].sum() / n_err),
                      spearman_k_true=float(spearmanr(kf[ka], tk[ka]).statistic),
                      pooled_auc=float(roc_auc_score(err[ks], s[ks])),
                      answer_auc=float(roc_auc_score(has_err, np.maximum.reduceat(s, off[:-1])[ka])))
        for b in ('AUTO+GAP', 'RECIPE'):
            if a != b:
                out[a][f'minus_{b}'] = S8.boot(c, stt[a], stt[b], Wa)
    S1.gate(f'{prm} RECIPE', out['RECIPE']['gap_prmscore'], REFC[prm]['AUTO18+SPEC18G']['gap_prmscore'])
    out['_info'] = dict(estimate={'RECIPE': erec, 'RAW17+SPEC17': e17, 'RAW17+SPEC17G': e17G}, true_prevalence=float(err[keep].mean()),
                        raw17_K=int(dr['K']), raw17_groups=gr.tolist(), names=names, n_errors=n_err, B_votes=B)
    return out


def main():
    res = {}
    for p in M.PRMS:
        t = time.time(); r = res[p] = run(p); i = r['_info']
        print(p, f'{time.time() - t:.0f}s', 'groups', i['raw17_groups'], 'true prev', round(i['true_prevalence'], 3))
        for a, e in i['estimate'].items():
            if not e.get('failed'):
                print(f"   estimate {a:14s} prev {e['prevalence']:.3f}  MAE sens {e['mae_psi']:.3f}  MAE spec {e['mae_eta']:.3f}")
        for a, o in r.items():
            if a == '_info':
                continue
            print(f"   {a:14s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} pooled {o['pooled_auc']:.3f} ansAUC {o['answer_auc']:.3f} fl/err {o['flags_over_errors']:.2f} rho_k {o['spearman_k_true']:.3f}"
                  + ''.join(f"  -{k[6:]} {o[k]['official']['delta']:+.2f}{np.round(o[k]['official']['ci'], 2)}" for k in o if k.startswith('minus_')), flush=True)
    n = lambda a, b: sum(1 for p in M.PRMS if a in res[p] and res[p][a][f'minus_{b}']['official']['ci'][0] > 0)
    res['readings'] = dict(Z1=n('RAW17+SPEC17G', 'RECIPE'), Z2=n('RAW17+SPEC17G', 'AUTO+GAP'))
    res['readings']['met'] = {k: v >= 3 for k, v in list(res['readings'].items())}
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['readings']))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')
