"""Stage A design aid, feature-only: how large the step-0 term is under five label-free size rules.
DEV SIDE ONLY. No correctness field is read (asserted). No arm is frozen or scored.

The rules, each applied to an arm's own dev head-2 score s (step-0 centering subtracts delta at position 0):
- median_all: median(s | pos 0) - median(s | pos >= 1), over all steps (PROTOCOL.md section 3 as written).
- median_gap: the same medians, over GAP candidate steps only (only candidates can be flagged).
- rate_gap: the delta that makes step-0 candidates exceed the matched-count threshold at the same rate as later
  candidates (fixed point: the threshold is re-solved at SynCal's count after each update).
- cols_all16 / cols_trio: column-level centering. Each channel's step-0 median in the head-2 input is moved to its
  median at positions >= 1, over all channels or over the trio (2, 11, 12) only. The score is linear in its columns,
  so this equals a score shift of sum_j w_j * delta_j.
Each is reported in score units and in SD of the arm's score, with the number of answers whose first flag falls at
step 0 at SynCal's matched count (a decision count, not a labelled one). Writes stageA_step0_rules.json.
"""
import numpy as np

import lib

P, G = lib.P, lib.G
STEP535_PB = dict(syncal_step0_first_flags=225, penalty_sd_for_144_flags=0.31)   # decisions/README.md


def step0_first(bench, gap, s, k, off, pos):
    _, flags, info = G.transfer(bench, gap, s, k, off)
    first = lib.L.pb_predict(flags, off)
    return int((first == 0).sum()), int((first >= 0).sum()), info['tie']


def rate_delta(bench, gap, s, k, off, pos, iters=50):
    g0, g1 = gap & (pos == 0), gap & (pos >= 1)
    delta = 0.0
    for _ in range(iters):
        tau, _, _ = G.transfer(bench, gap, lib.shift(s, pos == 0, delta), k, off)
        rate1 = float(np.mean(s[g1] > tau))
        new = float(np.quantile(s[g0], 1 - rate1) - tau)
        if abs(new - delta) < 1e-10:
            break
        delta = new
    tau, _, _ = G.transfer(bench, gap, lib.shift(s, pos == 0, delta), k, off)
    shifted = lib.shift(s, pos == 0, delta)
    return delta, dict(rate_step0=float(np.mean(shifted[g0] > tau)), rate_later=float(np.mean(s[g1] > tau)))


def run(bench):
    f = lib.features(bench)
    _, x2 = lib.rankgauss(f.raw, f.act)
    design = lib.load_json(lib.HERE / 'stageA_design.json')[bench]
    cons = P.canon([tuple(map(int, g.split(','))) for g in design['consensus'].split('|')])
    fits = dict(C=lib.fit_partition(x2, f.s1, cons), R3=lib.fit_mean(x2, f.s1))
    scores = dict(S2=f.z['score2'], C=fits['C'].s2, R3=fits['R3'].s2)
    weights = dict(S2=f.z['weights2'], C=fits['C'].w2, R3=fits['R3'].w2)
    g0, g1 = f.gap & (f.pos == 0), f.gap & (f.pos >= 1)
    tau0, _, _ = G.transfer(bench, f.gap, f.z['score2'], f.k, f.off)
    out = dict(n_step0_candidates=int(g0.sum()), n_later_candidates=int(g1.sum()),
               syncal_rate_step0=float(np.mean(f.z['score2'][g0] > tau0)),
               syncal_rate_later=float(np.mean(f.z['score2'][g1] > tau0)), arms={})
    for name, s in scores.items():
        sd = float(np.std(s))
        rules = dict(none=0.0, median_all=lib.step0_delta(s, f.pos),
                     median_gap=float(np.median(s[g0]) - np.median(s[g1])))
        rules['rate_gap'], rate_info = rate_delta(bench, f.gap, s, f.k, f.off, f.pos)
        w = weights[name]
        dj = np.array([np.median(x2[f.pos == 0, j]) - np.median(x2[f.pos >= 1, j]) for j in range(16)])
        assert np.allclose(x2 @ w, s, atol=1e-9)
        rules['cols_all16'] = float(w @ dj)
        rules['cols_trio'] = float(sum(w[j] * dj[j] for j in lib.TRIO))
        out['channel_step0_shift'] = dict(zip(lib.L.N16, dj.tolist()))
        rec = {}
        for rule, d in rules.items():
            n0, opened, tie = step0_first(bench, f.gap, lib.shift(s, f.pos == 0, d), f.k, f.off, f.pos)
            rec[rule] = dict(delta=d, delta_in_sd=d / sd, step0_first_flags=n0, opened=opened, tie=tie)
        rec['rate_gap'].update(rate_info)
        out['arms'][name] = rec
        print(bench, name, {r: (round(v['delta_in_sd'], 3), v['step0_first_flags']) for r, v in rec.items()}, flush=True)
    return out


def main():
    out = {bench: run(bench) for bench in lib.BENCHES}
    assert lib.LABELS_READ == [], lib.LABELS_READ
    out['step535_reference_pb'] = STEP535_PB
    out['labels_read'] = []
    lib.save(lib.HERE / 'stageA_step0_rules.json', out)


if __name__ == '__main__':
    main()
