"""Stage A, feature-only design quantities: the consensus partitions, the step-0 sizes and the cost of the nested
stability endpoint. DEV SIDE ONLY. No correctness field is read (asserted at the end). No arm is frozen or scored.
Writes stageA_design.json. Run with  .venv/bin/python -B .
"""
import numpy as np

import lib

P = lib.P
SYNCAL_PART = {'processbench': P.canon([[0, 3], [1, 4, 5], [2, 11, 12], [6, 7, 8, 10], [9], [13, 14, 15]]),
               'prmbench': P.canon([[0, 2, 3, 4], [1, 5, 10], [6, 7, 8], [9], [11, 12], [13, 14, 15]])}
K4_PB = P.canon([[0, 1, 3, 4, 5], [2, 11, 12], [6, 7, 8, 9, 10], [13, 14, 15]])


def run(bench):
    f = lib.features(bench)
    _, x2 = lib.rankgauss(f.raw, f.act)
    t = lib.Timer()
    parts = lib.bootstrap_partitions(f.raw, f.act, f.off, f.group, lib.B_CONSENSUS, lib.SEED_CONSENSUS[bench])
    seconds_consensus = t()
    cons = lib.consensus(parts)
    fit = lib.fit_partition(x2, f.s1, cons.part)
    syn = lib.fit_partition(x2, f.s1, SYNCAL_PART[bench])
    mean = lib.fit_mean(x2, f.s1)
    sd = lambda s: float(np.std(s))
    deltas = {name: dict(delta=lib.step0_delta(s, f.pos), delta_in_sd=lib.step0_delta(s, f.pos) / sd(s))
              for name, s in (('C', fit.s2), ('S2', f.z['score2']), ('R3', mean.s2))}
    # one inner consensus (B = 50) on one outer resample: the unit cost of the nested stability endpoint
    rng = np.random.default_rng(lib.SEED_STABILITY)
    _, inst, rows, off_b = lib.group_bootstrap(f.group, f.off, rng)
    t = lib.Timer()
    inner = lib.bootstrap_partitions(f.raw[rows], f.act[rows], off_b, inst, lib.N_INNER, lib.SEED_STABILITY * 1000)
    seconds_inner = t()
    edges = {(i, j): float(cons.A[i, j]) for i in range(16) for j in range(i + 1, 16)}
    near = sorted(edges.items(), key=lambda kv: abs(kv[1] - lib.THRESHOLD))[:5]
    rec = dict(
        consensus=P.pstr(cons.part), consensus_K=len(cons.part), rule=cons.rule,
        consensus_equals_syncal=cons.part == SYNCAL_PART[bench],
        consensus_equals_k4=(cons.part == K4_PB) if bench == 'processbench' else None,
        share_of_resamples_equal_to_consensus=cons.share, min_margin_to_threshold=cons.margin,
        closest_pairs_to_threshold=[dict(pair=list(k), A=v) for k, v in near],
        bootstrap_partition_frequencies=cons.frequencies, consensus_residual=fit.residual,
        syncal_residual=syn.residual, consensus_w2=[round(float(v), 4) for v in fit.w2],
        consensus_sign_vs_head1=float(np.sign(np.corrcoef(fit.s2, f.s1)[0, 1])),
        mean_sign=float(np.sign(mean.w2[0])), step0=deltas,
        inner_consensus=dict(B=lib.N_INNER, partition=P.pstr(lib.consensus(inner).part), seconds=seconds_inner),
        seconds_consensus_B200=seconds_consensus,
        estimated_minutes_nested_stability=round(lib.N_OUTER * seconds_inner / 60, 1))
    print(bench, {k: rec[k] for k in ('consensus', 'rule', 'consensus_equals_syncal', 'share_of_resamples_equal_to_consensus',
                                      'min_margin_to_threshold', 'seconds_consensus_B200',
                                      'estimated_minutes_nested_stability')}, flush=True)
    print(bench, 'step0', deltas, flush=True)
    return rec


def main():
    out = {bench: run(bench) for bench in lib.BENCHES}
    assert lib.LABELS_READ == [], lib.LABELS_READ
    out['labels_read'] = []
    lib.save(lib.HERE / 'stageA_design.json', out)
    print('Stage A design quantities written; no label read')


if __name__ == '__main__':
    main()
