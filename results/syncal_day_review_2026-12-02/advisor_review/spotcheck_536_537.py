"""Q7 spot-checks of Steps 536-537 numbers with own labels, metrics, folds and bootstrap (dev only).

Step 537: every arm is scored from its frozen flags (FROZEN_<bench>_dev.npz); stability from FROZEN_<bench>_stability.npz.
Step 536: cross-fitted and in-sample flags rebuilt as gap & (score > tau) from Step 534's frozen dev score arrays,
the taus printed in RESULT.json, and folds re-derived from the protocol's sha256 rule; contamination from
out/PAIRS_<bench>.npz parent uids and own labels.
"""
import hashlib
import json
import sys
from collections import Counter

import numpy as np

SCR = ('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
       '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/advisor_review')
sys.path.insert(0, SCR)
import common as C  # noqa: E402

D537 = C.ROOT + '/results/ssl_step0_stable_partition_v1_2026-12-02'
D536 = C.ROOT + '/results/ssl_full_answer_clean_host_v1_2026-12-02'
REPLAY = C.ROOT + '/results/ssl_feature_diagnostics_v1_2026-11-26/replay/{}_dev.npz'
out = {}


def metric(bench, lab, flags, gi, W):
    if bench == 'processbench':
        return C.pb_f1_boot(C.first_flag(flags, lab['off']), lab['lab'], lab['sub'], gi, W)[0]
    return C.prmscore_boot(flags, lab['err'], lab['keep'], lab['off'], gi, W)


def fmt(rows):
    s = C.summarize(rows)
    return f"{s['delta']:+.2f} [{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}] share<=0 {100*s['share_le0']:.1f}%"


def ari(a, b):
    """Adjusted Rand index between two partitions given as 'i,j|k|...' strings over the same items."""
    def labels(p):
        lab = {}
        for g, block in enumerate(p.split('|')):
            for i in block.split(','):
                lab[int(i)] = g
        return lab
    la, lb = labels(a), labels(b)
    items = sorted(la)
    ct = Counter((la[i], lb[i]) for i in items)
    comb = lambda x: x * (x - 1) / 2  # noqa: E731
    s_ij = sum(comb(v) for v in ct.values())
    s_a = sum(comb(v) for v in Counter(la[i] for i in items).values())
    s_b = sum(comb(v) for v in Counter(lb[i] for i in items).values())
    n = comb(len(items))
    exp = s_a * s_b / n
    mx = (s_a + s_b) / 2
    return 1.0 if mx == exp else (s_ij - exp) / (mx - exp)


# ============================================================ Step 537
for bench in ('processbench', 'prmbench'):
    lab = C.labels(bench, 'dev')
    z = np.load(f'{D537}/FROZEN_{bench}_dev.npz', allow_pickle=False)
    assert np.array_equal(z['uids'], lab['uids']) and np.array_equal(z['off'], lab['off'])
    W, gi, G = C.boot_weights(lab['group'])
    arms = [k[len('flags_'):] for k in z.files if k.startswith('flags_')]
    val = {a: metric(bench, lab, z[f'flags_{a}'].astype(bool), gi, W) for a in arms}
    rec = {'point': {a: round(float(v[0]), 2) for a, v in val.items()}}
    pairs = [('C', 'R1'), ('C', 'S1'), ('S2', 'R1'), ('S1', 'R1'), ('C', 'P1_last'), ('C', 'P1_step1'), ('C', 'R2'),
             ('C', 'R3'), ('R3', 'R3b'), ('R2', 'R1'), ('C_recal', 'R1'), ('S2_recal', 'R1'), ('C_xfit', 'SynCal_xfit')]
    pairs += [('C', f'P3_{i}') for i in range(5)]
    rec['contrasts'] = {f'{a} - {b}': fmt(val[a] - val[b]) for a, b in pairs}
    p2 = [val[f'P2_{i:02d}'][0] for i in range(20)]
    rec['C_rank_among_C_and_P2'] = int(1 + sum(v > val['C'][0] for v in p2))
    rec['P2_median_range'] = [round(float(np.median(p2)), 2), round(float(min(p2)), 2), round(float(max(p2)), 2)]
    if bench == 'processbench':
        err = lab['lab'] >= 0
        cnt = {}
        for a in ('R1', 'C', 'S1', 'S2', 'R2', 'R3', 'P3_0', 'C_recal'):
            pr = C.first_flag(z[f'flags_{a}'].astype(bool), lab['off'])
            cnt[a] = dict(exact=int((err & (pr == lab['lab'])).sum()), clean=int((~err & (pr < 0)).sum()),
                          opened=int((pr >= 0).sum()), step0=int((pr == 0).sum()),
                          step0_exact=int(((pr == 0) & (lab['lab'] == 0)).sum()))
        rec['counts'] = cnt
    else:
        rec['flagged_steps'] = {a: int(z[f'flags_{a}'].sum()) for a in ('R1', 'C', 'C_recal')}
    # stability
    st = np.load(f'{D537}/FROZEN_{bench}_stability.npz', allow_pickle=False)
    assert np.array_equal(st['uids'], lab['uids'])
    W1 = np.ones((1, G))
    stab = {}
    for proc in ('syncal', 'C'):
        F = st[f'flags_{proc}']
        v = np.array([metric(bench, lab, F[r].astype(bool), gi, W1)[0] for r in range(F.shape[0])])
        stab[proc] = dict(p05_p50_p95=np.round(np.percentile(v, [5, 50, 95]), 2).tolist(), sd=round(float(v.std(ddof=1)), 3),
                          sd_ddof0=round(float(v.std()), 3))
    # which partition is SynCal's frozen one? match frozen SynCal weights to refit weights
    rp = np.load(REPLAY.format(bench), allow_pickle=False)
    w_frozen = np.asarray(rp['weights2'], float)
    dist = np.abs(st['w2_syncal'] - w_frozen).max(axis=1)
    near = int(np.argmin(dist))
    syncal_part = str(st['part_syncal'][near])
    design = json.load(open(f'{D537}/stageA_design.json'))[bench]
    cons = design['consensus']
    stab['syncal_frozen_partition_by_weight_match'] = dict(partition=syncal_part, max_abs_weight_diff=float(dist[near]))
    stab['share_same_as_full_dev'] = dict(
        syncal=float(np.mean(st['part_syncal'] == syncal_part)), C=float(np.mean(st['part_C'] == cons)))
    stab['mean_ARI_vs_full_dev'] = dict(syncal=round(float(np.mean([ari(p, syncal_part) for p in st['part_syncal']])), 3),
                                        C=round(float(np.mean([ari(p, cons) for p in st['part_C']])), 3))
    stab['syncal_procedure_partition_freq'] = Counter(map(str, st['part_syncal'])).most_common(3)
    if bench == 'processbench':
        stab['step0_first_flags_p05_p50_p95'] = {p: np.percentile(st['step0_first_flags'][:, i], [5, 50, 95]).tolist()
                                                 for i, p in enumerate(('syncal', 'C'))}
    rec['stability'] = stab
    out[f'537_{bench}'] = rec

# ============================================================ Step 536
R = json.load(open(f'{D536}/RESULT.json'))
STUDY_SEED = 20261202


def folds(group, sub, bench):
    strata = {}
    for g in np.unique(group):
        st = '+'.join(sorted(set(sub[group == g]))) if bench == 'processbench' else 'all'
        strata.setdefault(st, []).append(str(g))
    fold = {}
    for st, groups in strata.items():
        groups.sort(key=lambda g: hashlib.sha256(f'{STUDY_SEED}|{bench}|{g}'.encode()).hexdigest())
        for i, g in enumerate(groups):
            fold[g] = i % 2
    return np.array([fold[str(g)] for g in group])


def pb_counts(lab, flags):
    pr = C.first_flag(flags, lab['off'])
    err = lab['lab'] >= 0
    return dict(exact=int((err & (pr == lab['lab'])).sum()), clean=int((~err & (pr < 0)).sum()), opened=int((pr >= 0).sum()))


for bench in ('processbench', 'prmbench'):
    lab = C.labels(bench, 'dev')
    fz = np.load(C.FROZEN534.format(bench, 'dev'), allow_pickle=False)
    W, gi, G = C.boot_weights(lab['group'])
    sub = lab['sub'] if bench == 'processbench' else np.full(len(lab['uids']), 'prmbench')
    fold = folds(lab['group'], sub, bench)
    rb = R['benchmarks'][bench]
    rec = dict(fold_sizes=np.bincount(fold).tolist(), result_fold_sizes=rb.get('fold_answers'))
    gap = fz['gap'].astype(bool)
    nst = np.diff(lab['off'])
    vals = {}
    for sc_name, sc_key in (('original', 'score_original'), ('corrected', 'score_corrected')):
        s = fz[sc_key]
        for mode in ('cross_fitted', 'in_sample'):
            for arm in ('full_all', 'full_clean', 'prefix_incumbent'):
                node = rb['scores'][sc_name][mode].get(arm)
                if node is None:
                    continue
                if mode == 'cross_fitted':
                    taus = [c['tau'] for c in node['calibration']] if 'calibration' in node else node['tau']
                    thr = np.where(fold == 0, taus[1], taus[0])
                    flags = gap & (s > np.repeat(thr, nst))
                else:
                    tau = node['calibration']['tau'] if 'calibration' in node else node['tau']
                    flags = gap & (s > tau)
                v = metric(bench, lab, flags, gi, W)
                vals[(sc_name, mode, arm)] = v
                key = 'F1' if bench == 'processbench' else 'PRMScore'
                stored = node.get('F1', node.get('PRMScore', node.get('metric')))
                line = dict(mine=round(float(v[0]), 4), stored=round(float(stored), 4) if stored is not None else None)
                if bench == 'processbench':
                    line.update(mine_counts=pb_counts(lab, flags),
                                stored_counts=dict(exact=node.get('exact'), clean=node.get('clean'), opened=node.get('opened')))
                rec[f'{sc_name}/{mode}/{arm}'] = line
        for mode in ('cross_fitted', 'in_sample'):
            if (sc_name, mode, 'full_clean') in vals:
                rec[f'{sc_name}/{mode}: (a) full_clean - full_all'] = fmt(vals[(sc_name, mode, 'full_clean')] - vals[(sc_name, mode, 'full_all')])
                rec[f'{sc_name}/{mode}: full_all - prefix'] = fmt(vals[(sc_name, mode, 'full_all')] - vals[(sc_name, mode, 'prefix_incumbent')])
                rec[f'{sc_name}/{mode}: full_clean - prefix'] = fmt(vals[(sc_name, mode, 'full_clean')] - vals[(sc_name, mode, 'prefix_incumbent')])
    # contamination
    P = np.load(f'{D536}/out/PAIRS_{bench}.npz', allow_pickle=False)
    idx = {u: i for i, u in enumerate(lab['uids'])}
    pj = np.array([idx[str(u)] for u in P['parent_uid']])
    assert np.array_equal(pj, P['pj']), 'parent index order differs'
    first = lab['lab'][pj]
    k = P['k']
    rec['pairs'] = int(len(k))
    rec['parent_wrong_share'] = round(float(np.mean(first >= 0)), 4)
    if bench == 'prmbench':
        rec['parent_wrong_share_by_classification'] = round(float(np.mean(lab['cls'][pj] != 'correct')), 4)
    rec['child_first_error_before_k'] = round(float(np.mean((first >= 0) & (first < k))), 4)
    rec['child_first_error_at_k'] = round(float(np.mean(first == k)), 4)
    rec['child_first_error_after_k'] = round(float(np.mean(first > k)), 4)
    rec['oracle_pairs_truly_clean'] = int(np.sum(first < 0))
    rec['stored_q3'] = rb['descriptive']['q3_contamination'] if 'q3_contamination' in rb['descriptive'] else None
    out[f'536_{bench}'] = rec

print(json.dumps(out, indent=1, default=str))
json.dump(out, open(SCR + '/spotcheck_536_537.json', 'w'), indent=1, default=str)
