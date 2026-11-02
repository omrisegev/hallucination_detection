"""auto_raw_prm_v1, as frozen in PROTOCOL.json.   python auto_raw.py  -> RESULTS.json, run.log"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'count_decomposition_v1'))
import decompose as D  # noqa: E402  (setup() = REPLACE8 ranking, sum p, spectral prevalence)
CF, M, S1, K, S8, E = D.CF, D.M, D.S1, D.K, D.S8, D.E
REF = json.loads((HERE.parent / 'raw_prm_count_socratic_v1/RESULTS.json').read_text())


def global_flags(s, off, B):
    f = E.topk_flags(s, off, 1); rest = np.flatnonzero(~f)
    extra = max(0, B - int(f.sum()))
    f[rest[np.argsort(-s[rest], kind='stable')[:extra]]] = True
    return f


def main():
    res = {}
    for bench in ('prmbench', 'socratic'):
        c0, rank8, kh8, prev = D.setup(bench); off = c0.off
        k8 = np.maximum(1, np.rint(kh8)); B = int(round(prev * off[-1]))
        res[bench] = dict(prevalence_est=prev, budget=B, cells={})
        for p in M.PRMS:
            c = E.load(bench, p)
            if bench == 'socratic':
                c.groups = np.array([u.split(':')[-1] for u in c.ids])
            assert np.array_equal(c.off, off)
            _, ans_eval = K.eval_rows(c, bench)
            Z = E.channels(c, 'N16'); x = c.arms[K.prm_arm(c)]
            s_old, _ = S8.auto(Z, E.answer_z(x, off)); s_raw, d_raw = S8.auto(Z, (x - x.mean()) / x.std())
            S1.gate(f'{bench} {p} AUTO', S8.point(c, S8.stats(c, s_old, ans_eval))['gap_prmscore'], S1.S8_REF[(bench, p)]['gap_prmscore'])
            keep = c.keep.astype(bool); ka = c.keep[off[:-1]].astype(bool) & ans_eval
            tk = np.add.reduceat((c.err.astype(bool) & keep).astype(int), off[:-1])
            n_err = int(tk[ka].sum())

            def st(score, f):
                wa = E.per_answer_auc(c.err, score, off, c.keep if bench != 'prmbench' else None); wa[~ans_eval] = np.nan
                return wa, E.counts_by_answer(c, f) * ans_eval[:, None]
            arms = {'AUTO+GAP': st(s_old, S8.gap_flags(c, s_old)), 'AUTO_RAW+GAP': st(s_raw, S8.gap_flags(c, s_raw)),
                    'AUTO_RAW+GLOBAL': st(s_raw, global_flags(s_raw, off, B)), 'AUTO+GLOBAL': st(s_old, global_flags(s_old, off, B)),
                    'REPLACE8': st(rank8, E.topk_flags(rank8, off, k8))}
            fl = {'AUTO+GAP': S8.gap_flags(c, s_old), 'AUTO_RAW+GAP': S8.gap_flags(c, s_raw), 'AUTO_RAW+GLOBAL': global_flags(s_raw, off, B),
                  'AUTO+GLOBAL': global_flags(s_old, off, B), 'REPLACE8': E.topk_flags(rank8, off, k8)}
            W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
            out = {}
            for a, v in arms.items():
                kf = np.add.reduceat((fl[a] & keep).astype(int), off[:-1])
                out[a] = dict(**S8.point(c, v), flags_over_errors=float(kf[ka].sum() / n_err),
                              spearman_flags_true=float(spearmanr(kf[ka], tk[ka]).statistic))
            for a, b in (('AUTO_RAW+GAP', 'AUTO+GAP'), ('AUTO_RAW+GLOBAL', 'AUTO+GAP'), ('AUTO_RAW+GLOBAL', 'AUTO_RAW+GAP'),
                         ('AUTO_RAW+GLOBAL', 'REPLACE8'), ('AUTO+GLOBAL', 'AUTO+GAP')):
                out[f'{a} - {b}'] = S8.boot(c, arms[a], arms[b], Wa)
            out['prm_alone_raw'] = bool(d_raw['prm_alone']); out['K_raw'] = int(d_raw['K'])
            if p == M.PRMS[0]:
                S1.gate(f'{bench} REPLACE8', out['REPLACE8']['gap_prmscore'], REF[bench]['REPLACE8']['prmscore'])
            res[bench]['cells'][p] = out
            print(bench, p, {a: (round(out[a]['gap_prmscore'], 2), round(out[a]['within_auc'], 4), round(out[a]['flags_over_errors'], 2))
                              for a in arms}, flush=True)
            for k in ('AUTO_RAW+GAP - AUTO+GAP', 'AUTO_RAW+GLOBAL - AUTO+GAP', 'AUTO_RAW+GLOBAL - REPLACE8', 'AUTO+GLOBAL - AUTO+GAP'):
                o = out[k]['official']; print(f'    {k:28s} {o["delta"]:+.2f} [{o["ci"][0]:+.2f}, {o["ci"][1]:+.2f}]  AUC {out[k]["auc"]["delta"]:+.4f}')
        cs = res[bench]['cells']
        res[bench]['R2'] = int(sum(cs[p]['AUTO_RAW+GLOBAL - AUTO+GAP']['official']['ci'][0] > 0 for p in M.PRMS))
        res[bench]['R3'] = int(sum(cs[p]['AUTO_RAW+GLOBAL - REPLACE8']['official']['ci'][0] > 0 for p in M.PRMS))
        print(bench, 'R2', res[bench]['R2'], '/4  R3', res[bench]['R3'], '/4', flush=True)
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')
