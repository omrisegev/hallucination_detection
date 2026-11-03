"""auto18_spectral_v1, as frozen in PROTOCOL.json.   python run.py [bench prm]  -> RESULTS.json, run.log"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'raw_prm_count_socratic_v1'))
import confirm as CF  # noqa: E402
RC, SC, M, S1, K, S8, E = CF.RC, CF.SC, CF.M, CF.S1, CF.K, CF.S8, CF.E
REF8 = json.loads((HERE.parent / 'raw_prm_count_socratic_v1/RESULTS.json').read_text())


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fill(p, F, off, keep):
    first = np.zeros(len(p), bool); first[off[:-1]] = True
    last = np.zeros(len(p), bool); last[off[1:] - 1] = True
    pair = ~first & keep & np.r_[False, keep[:-1]]                      # (n-1, n) inside one answer, both kept
    pp, pn = np.r_[0., p[:-1]][pair], p[pair]
    a = float((pp * pn).sum() / pp.sum()); b = float(((1 - pp) * pn).sum() / (1 - pp).sum())
    lr = logit(np.array(a)) - logit(np.array(b))
    nb = (np.r_[False, F[:-1]] & ~first).astype(float) + (np.r_[F[1:], False] & ~last).astype(float)
    add = ~F & (nb > 0) & keep & (1 / (1 + np.exp(-(logit(p) + lr * nb))) > .5)
    return F | add, dict(a=a, b=b, log_rho=float(lr), added=int(add.sum()))


def spectral(V, anchor):
    sp = M.spectral_binary(V, anchor=anchor); prev = float(sp['prevalence'])
    return SC.posterior(V, sp['psi'], sp['eta'], prev), prev


def run(bench, prm):
    c = E.load(bench, prm); off = c.off
    if bench == 'socratic':
        c.groups = np.array([u.split(':')[-1] for u in c.ids])
    _, ans_eval = K.eval_rows(c, bench)
    Z = E.channels(c, 'N16'); zp = E.answer_z(c.arms[K.prm_arm(c)], off)
    if bench == 'prmbench':
        A = np.load(RC.DATA / f'ABL5_SCORES_{prm}.npz'); assert np.array_equal(A['offsets'], off); raw = 1. - A['reward']
    else:
        raw = c.arms['PRMPROB']
    s_auto, _ = S8.auto(Z, zp)
    S1.gate(f'{bench} {prm} AUTO', S8.point(c, S8.stats(c, s_auto, ans_eval))['gap_prmscore'], S1.S8_REF[(bench, prm)]['gap_prmscore'])
    X18 = np.column_stack([zp, (raw - raw.mean()) / raw.std(), Z])
    s18, d18 = S8.fit(X18, anchor=zp); g18 = np.asarray(d18['c'], int)
    V = np.empty((len(zp), 18))
    for j in range(18):
        x = X18[:, j] if j != 1 else None
        if j == 1:
            V[:, j] = np.where(raw > .5, 1., -1.); continue
        if j > 1 and np.corrcoef(x, s18)[0, 1] < 0:
            x = -x
        V[:, j] = np.where(S8.gap_flags(c, x), 1., -1.)
    keep = c.keep.astype(bool); err = c.err.astype(bool); ka = c.keep[off[:-1]].astype(bool) & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); n_err = int(tk[ka].sum())
    wk = c.keep if bench != 'prmbench' else None

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]

    F, info = {}, {}
    F['PRM+GAP'] = S8.gap_flags(c, zp); F['AUTO+GAP'] = S8.gap_flags(c, s_auto); F['AUTO18+GAP'] = S8.gap_flags(c, s18)
    score = {'PRM+GAP': zp, 'AUTO+GAP': s_auto}
    p, prev = spectral(V, 0)
    F['SPEC18'] = E.topk_flags(s18, off, np.maximum(1, np.rint(np.add.reduceat(p, off[:-1]))).astype(int))
    F['SPEC18+FILL'], info['fill_SPEC18'] = fill(p, F['SPEC18'], off, keep); info['prev_SPEC18'] = prev
    groups = np.unique(g18[g18 >= 0])
    info['groups'] = g18.tolist(); info['n_groups'] = int(len(groups))
    if len(groups) >= 3:
        VG = np.column_stack([np.where(V[:, g18 == g].mean(1) > 0, 1., -1.) for g in groups])
        pg, prevg = spectral(VG, int(np.flatnonzero(groups == g18[0])[0]))
        F['SPEC18G'] = E.topk_flags(s18, off, np.maximum(1, np.rint(np.add.reduceat(pg, off[:-1]))).astype(int))
        F['SPEC18G+FILL'], info['fill_SPEC18G'] = fill(pg, F['SPEC18G'], off, keep); info['prev_SPEC18G'] = prevg
    else:
        info['SPEC18G'] = 'failed: fewer than 3 L-SML groups'
    stt = {a: st(score.get(a, s18), f) for a, f in F.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    out = {}
    for a, f in F.items():
        kf = np.add.reduceat((f & keep).astype(int), off[:-1])
        out[a] = dict(**S8.point(c, stt[a]), flags_over_errors=float(kf[ka].sum() / n_err),
                      spearman_k_true=float(spearmanr(kf[ka], tk[ka]).statistic))
        if a != 'AUTO+GAP':
            out[a]['minus_AUTO+GAP'] = S8.boot(c, stt[a], stt['AUTO+GAP'], Wa)
    for a, b in (('SPEC18+FILL', 'SPEC18'), ('SPEC18G+FILL', 'SPEC18G'), ('SPEC18', 'PRM+GAP'), ('SPEC18G', 'PRM+GAP'),
                 # post hoc, added after reading the frozen run (run_frozen.log): does the count add over AUTO18's own GAP?
                 ('SPEC18', 'AUTO18+GAP'), ('SPEC18G', 'AUTO18+GAP'), ('SPEC18+FILL', 'AUTO18+GAP'), ('SPEC18G+FILL', 'AUTO18+GAP'),
                 ('AUTO18+GAP', 'PRM+GAP'), ('SPEC18G+FILL', 'PRM+GAP')):
        if a in stt and b in stt:
            out[a][f'minus_{b}'] = S8.boot(c, stt[a], stt[b], Wa)
    pair = np.r_[False, keep[:-1]] & keep; pair[off[:-1]] = False
    e_prev = np.r_[False, err[:-1]][pair]; e_n = err[pair]
    info.update(true_prevalence=float(err[keep].mean()), true_a=float(e_n[e_prev].mean()), true_b=float(e_n[~e_prev].mean()),
                n_errors=n_err, lsml_K=int(d18['K']))
    out['_info'] = info
    return out


def main():
    cells = [tuple(sys.argv[1:3])] if len(sys.argv) > 2 else [(b, p) for b in ('prmbench', 'socratic') for p in M.PRMS]
    res = {}
    for b, p in cells:
        t = time.time(); r = res[f'{b}|{p}'] = run(b, p)
        print(b, p, f'{time.time() - t:.0f}s', {k: v for k, v in r['_info'].items() if k != 'groups'}, 'groups', r['_info']['groups'])
        for a, o in r.items():
            if a == '_info':
                continue
            print(f"   {a:13s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f} rho_k {o['spearman_k_true']:.3f}"
                  + ''.join(f"  -{x} {o[k]['official']['delta']:+.2f}{np.round(o[k]['official']['ci'], 2)}" for k in o if k.startswith('minus_') for x in [k[6:]]), flush=True)
    if len(cells) > 1:
        def n_pos(bench, a, b):
            return sum(1 for p in M.PRMS if a in res[f'{bench}|{p}'] and res[f'{bench}|{p}'][a][f'minus_{b}']['official']['ci'][0] > 0)
        BB = ('prmbench', 'socratic')
        res['readings'] = dict(
            Q1={b: n_pos(b, 'SPEC18', 'AUTO+GAP') for b in BB}, Q2={b: n_pos(b, 'SPEC18G', 'AUTO+GAP') for b in BB},
            Q3_SPEC18={b: n_pos(b, 'SPEC18+FILL', 'SPEC18') for b in BB}, Q3_SPEC18G={b: n_pos(b, 'SPEC18G+FILL', 'SPEC18G') for b in BB})
        res['readings']['met'] = {q: all(v >= 3 for v in res['readings'][q].values()) for q in ('Q1', 'Q2', 'Q3_SPEC18', 'Q3_SPEC18G')}
        res['context_REPLACE8'] = {b: REF8[b]['REPLACE8']['prmscore'] for b in BB}
        res['parity'] = S1.PAR
        (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res['readings']))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')
