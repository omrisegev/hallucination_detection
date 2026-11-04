"""Part 1 (labelled diagnostic): does the far-pair premise hold?  python premise.py -> premise.json, premise.log

For every evaluated answer, kept steps only, in order. Quantities:
  opp(d)        P(y_i != y_j) for pairs at kept-step distance d (d = 1..8, 9-16, 17+), and by relative-position gap.
  null_answer   same pairs, labels shuffled inside the answer (keeps each answer's error count, kills order):
                expected opposite rate 2k(n-k)/(n(n-1)) per pair.
  null_pos      position-only null: steps independent with P(err) = global error rate at that relative-position decile
                (keeps 'late steps are more often wrong', kills answer composition).
  first/last    P(first err), P(last err), P(first != last); pseudo-label noise of first-m / last-m blocks.
  shape         among answers with >= 1 error: share whose labels are a single 0..0 1..1 run ('cascade'), share with
                a single error step, share where last step is an error.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DB = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 8), (9, 16), (17, 10 ** 6)]
RB = [(0, .25), (.25, .5), (.5, .75), (.75, 1.01)]


def answers(d):
    off, keep, ans_eval = d['off'], d['keep'], d['ans_eval']
    err = d['c'].err.astype(bool)
    for a in range(len(off) - 1):
        if not ans_eval[a]:
            continue
        sl = slice(off[a], off[a + 1]); k = keep[sl]
        y = err[sl][k]
        if len(y) >= 2:
            yield a, y.astype(int)


def run(d):
    A = list(answers(d))
    # global position profile by relative-position decile
    rel_all = np.concatenate([np.arange(len(y)) / (len(y) - 1) for _, y in A]); y_all = np.concatenate([y for _, y in A])
    dec = np.minimum((rel_all * 10).astype(int), 9); prof = np.array([y_all[dec == b].mean() for b in range(10)])
    acc = {('d', b): [0., 0., 0., 0.] for b in DB} | {('r', b): [0., 0., 0., 0.] for b in RB}   # obs, null_ans, null_pos, n
    for _, y in A:
        n = len(y); kk = y.sum(); rel = np.arange(n) / (n - 1); pz = prof[np.minimum((rel * 10).astype(int), 9)]
        i, j = np.triu_indices(n, 1)
        opp = (y[i] != y[j]).astype(float)
        na = 2 * kk * (n - kk) / (n * (n - 1))
        npz = pz[i] * (1 - pz[j]) + pz[j] * (1 - pz[i])
        dd, rr = j - i, rel[j] - rel[i]
        for b in DB:
            m = (dd >= b[0]) & (dd <= b[1]); a = acc[('d', b)]
            a[0] += opp[m].sum(); a[1] += na * m.sum(); a[2] += npz[m].sum(); a[3] += m.sum()
        for b in RB:
            m = (rr >= b[0]) & (rr < b[1]); a = acc[('r', b)]
            a[0] += opp[m].sum(); a[1] += na * m.sum(); a[2] += npz[m].sum(); a[3] += m.sum()
    tab = {f'{t}{b[0]}-{b[1]}': dict(opp=v[0] / v[3], null_answer=v[1] / v[3], null_pos=v[2] / v[3], pairs=int(v[3]))
           for (t, b), v in acc.items() if v[3] > 0}
    fl = np.array([[y[0], y[-1]] for _, y in A])
    er = [y for _, y in A if y.any()]
    cascade = np.mean([np.all(np.diff(y) >= 0) for y in er])                 # 0..0 1..1
    single = np.mean([y.sum() == 1 for y in er])
    contig = np.mean([np.sum(np.diff(np.r_[0, y]) == 1) == 1 for y in er])  # one contiguous error run
    noise = {}
    for m in (1, 2, 3, 'q25'):
        F, L = [], []
        for _, y in A:
            mm = max(1, int(np.ceil(len(y) / 4))) if m == 'q25' else m
            if len(y) < 2 * mm:
                continue
            F.append(y[:mm]); L.append(y[-mm:])
        F, L = np.concatenate(F), np.concatenate(L)
        noise[str(m)] = dict(first_block_err=float(F.mean()), last_block_err=float(L.mean()), n_first=len(F))
    return dict(n_answers=len(A), n_steps=int(len(y_all)), prev=float(y_all.mean()),
                clean_answers=float(np.mean([not y.any() for _, y in A])),
                pos_profile=np.round(prof, 3).tolist(), pairs=tab,
                first_err=float(fl[:, 0].mean()), last_err=float(fl[:, 1].mean()), first_ne_last=float((fl[:, 0] != fl[:, 1]).mean()),
                p_last_err_given_any=float(np.mean([y[-1] for y in er])), cascade_share=float(cascade),
                single_error_share=float(single), one_run_share=float(contig), block_noise=noise,
                mean_len=float(np.mean([len(y) for _, y in A])))


def main():
    res = {}
    for f in sorted((HERE / 'cache').glob('*.pkl')):
        d = pickle.load(open(f, 'rb')); r = res[f.stem] = run(d)
        print(f.stem, f"answers {r['n_answers']} steps {r['n_steps']} prev {r['prev']:.3f} clean {r['clean_answers']:.3f} len {r['mean_len']:.1f}")
        print('  pos profile', r['pos_profile'])
        print(f"  first err {r['first_err']:.3f} last err {r['last_err']:.3f} first!=last {r['first_ne_last']:.3f} | among err answers: last err {r['p_last_err_given_any']:.3f} cascade {r['cascade_share']:.3f} single {r['single_error_share']:.3f} one-run {r['one_run_share']:.3f}")
        for k, v in r['pairs'].items():
            print(f"  {k:10s} opp {v['opp']:.3f} null_ans {v['null_answer']:.3f} null_pos {v['null_pos']:.3f} pairs {v['pairs']}")
        print('  block noise', {k: (round(v['first_block_err'], 3), round(v['last_block_err'], 3)) for k, v in r['block_noise'].items()})
    (HERE / 'premise.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
