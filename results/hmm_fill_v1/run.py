"""hmm_fill_v1, as frozen in PROTOCOL.json.   python run.py  -> RESULTS.json, run.log"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hmm as H  # noqa: E402
spec = importlib.util.spec_from_file_location('auto18_run', HERE.parent / 'auto18_spectral_v1/run.py')
R = importlib.util.module_from_spec(spec); sys.modules['auto18_run'] = R; spec.loader.exec_module(R)
RC, M, S1, K, S8, E = R.RC, R.M, R.S1, R.K, R.S8, R.E
REF = json.loads((HERE.parent / 'auto18_spectral_v1/RESULTS.json').read_text())
TRUE_AB = {'prmbench': (.417, .123), 'socratic': (.628, .252)}


def recipe(bench, prm):
    """AUTO18 + spectral group count, line for line as auto18_spectral_v1 arm SPEC18G."""
    c = E.load(bench, prm); off = c.off
    if bench == 'socratic':
        c.groups = np.array([u.split(':')[-1] for u in c.ids])
    Z = E.channels(c, 'N16'); zp = E.answer_z(c.arms[K.prm_arm(c)], off)
    raw = 1. - np.load(RC.DATA / f'ABL5_SCORES_{prm}.npz')['reward'] if bench == 'prmbench' else c.arms['PRMPROB']
    X18 = np.column_stack([zp, (raw - raw.mean()) / raw.std(), Z])
    s18, d18 = S8.fit(X18, anchor=zp); g18 = np.asarray(d18['c'], int)
    V = np.empty((len(zp), 18))
    for j in range(18):
        if j == 1:
            V[:, j] = np.where(raw > .5, 1., -1.); continue
        x = X18[:, j]
        if j > 1 and np.corrcoef(x, s18)[0, 1] < 0:
            x = -x
        V[:, j] = np.where(S8.gap_flags(c, x), 1., -1.)
    groups = np.unique(g18[g18 >= 0])
    VG = np.column_stack([np.where(V[:, g18 == g].mean(1) > 0, 1., -1.) for g in groups])
    sp = M.spectral_binary(VG, anchor=int(np.flatnonzero(groups == g18[0])[0])); prev = float(sp['prevalence'])
    p = R.SC.posterior(VG, sp['psi'], sp['eta'], prev)
    F = E.topk_flags(s18, off, np.maximum(1, np.rint(np.add.reduceat(p, off[:-1]))).astype(int))
    return c, s18, VG, sp, prev, p, F


def run(bench, prm):
    c, s18, VG, sp, prev, p, F_rec = recipe(bench, prm); off = c.off
    _, ans_eval = K.eval_rows(c, bench); keep = c.keep.astype(bool); err = c.err.astype(bool)
    F_fill, _ = R.fill(p, F_rec, off, keep)
    le1, le0 = H.log_emissions(VG, sp['psi'], sp['eta'])
    q, em = H.em(le1, le0, off, start=prev)
    k = np.maximum(1, np.rint(np.add.reduceat(q, off[:-1]))).astype(int)
    F_map = (q > .5) | E.topk_flags(q, off, np.ones(len(off) - 1, int))
    wk = c.keep if bench != 'prmbench' else None
    ka = c.keep[off[:-1]].astype(bool) & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); n_err = int(tk[ka].sum())

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    arms = {'RECIPE': (s18, F_rec), 'RECIPE+NAIVEFILL': (s18, F_fill), 'HMM_COUNT': (s18, E.topk_flags(s18, off, k)),
            'HMM_RANK': (q + 1e-9 * s18, E.topk_flags(q + 1e-9 * s18, off, k)), 'HMM_MAP': (q + 1e-9 * s18, F_map)}
    stt = {a: st(*v) for a, v in arms.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    out = {}
    for a, (s, f) in arms.items():
        kf = np.add.reduceat((f & keep).astype(int), off[:-1])
        out[a] = dict(**S8.point(c, stt[a]), flags_over_errors=float(kf[ka].sum() / n_err))
        for b in ('RECIPE', 'RECIPE+NAIVEFILL'):
            if a != b:
                out[a][f'minus_{b}'] = S8.boot(c, stt[a], stt[b], Wa)
    ref = REF[f'{bench}|{prm}']
    S1.gate(f'{bench} {prm} RECIPE', out['RECIPE']['gap_prmscore'], ref['SPEC18G']['gap_prmscore'])
    S1.gate(f'{bench} {prm} NAIVEFILL', out['RECIPE+NAIVEFILL']['gap_prmscore'], ref['SPEC18G+FILL']['gap_prmscore'])
    out['_info'] = dict(em=em, spectral_prevalence=prev, mean_q=float(q[keep].mean()), true_prevalence=float(err[keep].mean()),
                        true_a=TRUE_AB[bench][0], true_b=TRUE_AB[bench][1])
    return out


def main():
    res = {}
    for b in ('prmbench', 'socratic'):
        for p in M.PRMS:
            t = time.time(); r = res[f'{b}|{p}'] = run(b, p); i = r['_info']; e = i['em']
            print(b, p, f'{time.time() - t:.0f}s', f"EM pi {e['pi']:.3f} a {e['a']:.3f} b {e['b']:.3f} (true a {i['true_a']} b {i['true_b']}) iters {e['iters']} monotone {e['loglik_monotone']}"
                  f"  mean q {i['mean_q']:.3f} spectral prev {i['spectral_prevalence']:.3f} true {i['true_prevalence']:.3f}")
            for a, o in r.items():
                if a == '_info':
                    continue
                print(f"   {a:17s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f}"
                      + ''.join(f"  -{k[6:]} {o[k]['official']['delta']:+.2f}{np.round(o[k]['official']['ci'], 2)}" for k in o if k.startswith('minus_')), flush=True)
    rd = {}
    for a, h in (('HMM_COUNT', 'H1'), ('HMM_RANK', 'H2'), ('HMM_MAP', 'H3')):
        soc = sum(res[f'socratic|{p}'][a]['minus_RECIPE']['official']['ci'][0] > 0 for p in M.PRMS)
        prb = sum(res[f'prmbench|{p}'][a]['minus_RECIPE']['official']['ci'][1] > 0 for p in M.PRMS)
        rd[h] = dict(socratic_wins=int(soc), prmbench_not_worse=int(prb), met=bool(soc >= 3 and prb >= 3))
    res['readings'] = rd; res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(rd))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')
