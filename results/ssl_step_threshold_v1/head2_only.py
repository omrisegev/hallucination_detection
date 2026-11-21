"""Is head 1 (within-answer L-SML + GAP candidates) needed? Head-2-only variants (descriptive, 2026-11-21).

H2_same_tau   : flag every step with sg > tau_C (rule C's frozen tau, no GAP candidates).
H2_recal      : flag every step with sg > tau2; tau2 = (1 - beta) quantile of sg over ALL pseudo-clean steps, beta chosen
                on the synthetic pseudo-benchmark exactly as rule C (max pseudo-metric, ties -> largest).
H2_argmax     : per answer, flag only the step with the largest sg, if sg > tau3; tau3 chosen the same way over the
                per-answer max sg of pseudo-clean answers.
Reference arms: rule C, and head 1 only (L-SML + GAP). Dev = selection data; test = already used by the frozen runs.
"""
import json, sys
from pathlib import Path

import numpy as np

WS = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws')
HERE = Path(__file__).resolve().parent; OUT = HERE / 'out'
sys.path.insert(0, str(WS / 'agentX1'))
from common import load_dev, RA, L, D, S, WDIR, GOLD  # noqa: E402

GRID = np.round(np.arange(0, 1.0001, .01), 2)
TAU_C = {'processbench': 1.4023637527655426, 'prmbench': 2.035306788637433}


def pmetric(bench, flags, off, kerr, sub):
    if bench == 'processbench':
        return L.pb_metrics(L.pb_predict(flags, off), kerr, sub)['average F1']
    err = np.zeros(off[-1], bool); w = kerr >= 0; err[off[:-1][w] + kerr[w]] = True
    return L.prmscore(err, flags, np.ones(off[-1], bool), off)


def argmax_flags(sg, off, tau):
    f = np.zeros(len(sg), bool)
    for a, b in zip(off[:-1], off[1:]):
        j = a + int(np.argmax(sg[a:b]))
        if sg[j] > tau: f[j] = True
    return f


def amax(sg, off):
    return np.maximum.reduceat(sg, off[:-1])


def choose(bench, ref, make_flags, off, kerr, sub):
    taus = [(-np.inf if g >= 1 else (ref.max() if g <= 0 else float(np.quantile(ref, 1 - g)))) for g in GRID]
    cur = np.array([pmetric(bench, make_flags(t), off, kerr, sub) for t in taus])
    b = GRID[np.flatnonzero(cur >= cur.max() - 1e-12)].max()
    return float(b), float(taus[list(GRID).index(b)]), cur.tolist()


def main():
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    labels = json.load(open(WDIR / 'inputs' / 'prmbench_C_labels.json'))
    gold = {g['uid']: g for g in json.load(open(GOLD))}
    RES = {}
    for bench, ph in (('processbench', 'PHASE1_TEST_FLAGS.npz'), ('prmbench', 'PRMB_PHASE1_TEST_FLAGS.npz')):
        key = 'F1' if bench == 'processbench' else 'PRMScore'
        B = load_dev(bench, draws=2000); Cd, f0 = B['Cd'], B['f0']
        sgd = B['sgC'] * (1. if np.corrcoef(B['sgC'], B['s0'])[0, 1] >= 0 else -1.)
        C = D.load_pool(WDIR, bench, 'C', split, gold, labels); T = C.subset(C.side == 'test')
        P = np.load(OUT / ph); assert (P['uids'] == T.uids).all()
        bt = S.Boot(T.group, 2000)
        z = np.load(WS / f'agentS2/out/RULES_{bench}.npz', allow_pickle=True)
        kerr, plen, psg = z['pseudo_kerr'], z['pseudo_len'], z['pseudo_sg']
        off = np.r_[0, np.cumsum(plen)].astype(np.int64); npair = int((kerr < 0).sum()); nc = int(off[npair])
        sub = np.array([u.rsplit('-', 1)[0] for u in z['pseudo_parent']])
        b2, t2, c2 = choose(bench, psg[:nc], lambda t: psg > t, off, kerr, sub)
        b3, t3, c3 = choose(bench, amax(psg, off)[:npair], lambda t: argmax_flags(psg, off, t), off, kerr, sub)
        arms_dev = dict(head1_only=f0, rule_C=f0 & (sgd > TAU_C[bench]), H2_same_tau=sgd > TAU_C[bench],
                        H2_recal=sgd > t2, H2_argmax=argmax_flags(sgd, Cd.off, t3))
        arms_test = dict(head1_only=P['f0'], rule_C=P['flagsC'], H2_same_tau=P['sgT'] > TAU_C[bench],
                         H2_recal=P['sgT'] > t2, H2_argmax=argmax_flags(P['sgT'], T.off, t3))
        Rd = {k: RA.score_flags(Cd, v, B['bd'].W, B['bd'].gi) for k, v in arms_dev.items()}
        Rt = {k: RA.score_flags(T, v, bt.W, bt.gi) for k, v in arms_test.items()}

        def pack(R, arms, P0):
            out = {}
            for k, v in R.items():
                d = v['_boot'][key] - R['rule_C']['_boot'][key]
                zero = np.add.reduceat(arms[k].astype(int), P0.off[:-1]) == 0
                o = {key: v[key], 'ci': L.ci(v['_boot'][key]), 'minus_rule_C': float(d[0]), 'minus_rule_C_ci': L.ci(d),
                     'zero_flag_share': float(zero.mean()), 'flags_per_answer': float(arms[k].sum() / P0.n)}
                if bench == 'processbench':
                    o.update(SLA=v['SLA'], err_acc=v['err_acc'], clean_acc=v['clean_acc'])
                else:
                    o.update(TPR_err=v['TPR_err'], FPR_err=v['FPR_err'])
                out[k] = o
            return out
        RES[bench] = dict(tau_C=TAU_C[bench], H2_recal=dict(beta=b2, tau=t2), H2_argmax=dict(beta=b3, tau=t3),
                          dev=pack(Rd, arms_dev, Cd), test=pack(Rt, arms_test, T))
        print(bench, json.dumps(RA.rnd({k: RES[bench][k] for k in ('H2_recal', 'H2_argmax')}, 3)))
        for side in ('dev', 'test'):
            for k, v in RES[bench][side].items():
                print(f'  {side:4} {k:12} {key} {v[key]:.2f}  vs C {v["minus_rule_C"]:+.2f} {np.round(v["minus_rule_C_ci"], 2)}'
                      f'  zero {v["zero_flag_share"]:.2f}  flags/ans {v["flags_per_answer"]:.2f}'
                      + (f'  err_acc {v["err_acc"]:.1f} clean_acc {v["clean_acc"]:.1f}' if bench == 'processbench' else f'  TPR {v["TPR_err"]:.1f} FPR {v["FPR_err"]:.1f}'))
    json.dump(RA.rnd(RES, 4), open(OUT / 'HEAD2_ONLY.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
