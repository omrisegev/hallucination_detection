"""Third follow-up, DEV ONLY.
  H. PB (label-using): what SynCal's and each arm's step-0 first flags are (hit at gold 0 / error flagged too early /
     clean answer flagged), and the same for step 1.
  I. PRMB brief: the step-0 penalty on the original score, sized label-free so that its number of step-0 flags equals
     the real-table arm's, and on two noise arms (does the PB-motivated step-0 lever help or hurt PRMBench?).
Run:  .venv/bin/python -B results/ssl_placebo_mechanism_v1_2026-12-02/decisions/run_extra3.py
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import dlib as X
import run_decisions as RD

L, G, R = X.L, X.G, X.R


def first_flag_kinds(B, pred, step):
    lab = B.data.lab
    at = pred == step
    return dict(n=int(at.sum()), hit=int((at & (lab == step)).sum()), error_flagged_too_early=int((at & (lab > step)).sum()),
                error_flagged_too_late=int((at & (lab >= 0) & (lab < step)).sum()), clean=int((at & (lab < 0)).sum()))


def main():
    out = dict(scope='dev only', H={}, I={})
    with TemporaryDirectory(dir=X.TMP, prefix='dec-extra3-') as tmp:
        _, tr = X.Pos.load_transforms(X.BUNDLE / 'code.zip', Path(tmp))
        # H. PB step-0 / step-1 first flags
        B = X.load_dev('processbench')
        X.reproduce_syncal(B)
        real = {name: tr.pos_table(B.raw[:, j], B.pool) for name, j in X.COLS.items()}
        arms = RD.build_arms(B, tr, real)
        assert np.abs(arms['real_table']['H'].s - B.fz['score_corrected']).max() < 1e-9
        preds = dict(syncal=L.pb_predict(B.syn, B.off), **{n: L.pb_predict(v['flags'], B.off) for n, v in arms.items()})
        lab = B.data.lab
        out['H']['gold_first_error_at'] = {str(s): int((lab == s).sum()) for s in (0, 1)}
        for n, p in preds.items():
            out['H'][n] = {str(s): first_flag_kinds(B, p, s) for s in (0, 1)}
            print('H', n, out['H'][n], flush=True)
        # I. PRMB step-0 penalty
        P = X.load_dev('prmbench')
        X.reproduce_syncal(P)
        S = X.Scorer(P)
        realp = {name: tr.pos_table(P.raw[:, j], P.pool) for name, j in X.COLS.items()}
        armsp = RD.build_arms(P, tr, realp)
        assert np.abs(armsp['real_table']['H'].s - P.fz['score_corrected']).max() < 1e-9
        p0 = (P.pos == 0)
        target = int((armsp['real_table']['flags'] & p0).sum())
        out['I']['step0_flags'] = dict(syncal=int((P.syn & p0).sum()),
                                       **{n: int((v['flags'] & p0).sum()) for n, v in armsp.items()})
        for name, s in (('original', P.s_syn), ('noise0_zero_table', armsp['noise0_zero_table']['H'].s),
                        ('noise2_zero_table', armsp['noise2_zero_table']['H'].s)):
            sd = s.std()
            best = None
            for d0 in sorted(np.round(np.arange(-1, 2.0001, .01), 2), key=abs):
                _, f, _ = X.matched(P, s - d0 * sd * p0)
                gap_ = abs(int((f & p0).sum()) - target)
                if best is None or gap_ < best[0]:
                    best = (gap_, float(d0), f)
            _, d0, f = best
            sc = S.score(flags=f)
            out['I'][f'{name}+step0_penalty'] = dict(delta0_sd=d0, step0_flags=int((f & p0).sum()), PRMScore=sc['PRMScore'],
                                                     vs_syncal=S.vs_syn(sc))
            print('I', name, out['I'][f'{name}+step0_penalty'], flush=True)
    RD.save('dev_extra3.json', out)


if __name__ == '__main__':
    main()
