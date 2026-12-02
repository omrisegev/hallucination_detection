"""Stage 2: the math of the head-2 partition rule on dev, and the named red-team arms rebuilt on dev only.

A. On the ORIGINAL dev matrix (SynCal's head 2): covariance R, Eq.15 score matrix, residual curve over K = 2..8, the
   relative residual margin of the chosen K, the within/cross split of each residual, the normalized-Laplacian spectrum,
   the dependence of the chosen partition on the spectral-clustering seed (random_state=42 in the frozen code),
   residuals and weights of alternative partitions, and the share of each score-matrix entry that comes from terms
   involving the trio (cols 2, 11, 12).
B. The named arms (real / zero / 20 permuted tables / noise x 2 tables x 5 seeds): K, partition, w2, dev metric, and two
   forced-partition swaps (arm matrix with SynCal's partition; original matrix with the arm's partition).
Dev labels are used ONLY to score flags (metric); nothing label-derived enters any fit.
"""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import ps_common as P

FU = P.FU
TRIO = list(P.TRIO)


def cov16(x2):
    X = np.ascontiguousarray(x2, dtype=float)
    return np.cov(X.T)


def residual_parts(Rm, c):
    v_on, v_off = FU._estimate_von_voff(Rm, np.asarray(c), loading_scale='unit')
    c = np.asarray(c)
    same = c[:, None] == c[None, :]
    pred = np.where(same, np.outer(v_on, v_on), np.outer(v_off, v_off))
    d = (pred - Rm) ** 2
    np.fill_diagonal(d, 0.)
    off = ~np.eye(len(c), dtype=bool)
    return dict(total=float(d.sum()), within=float(d[same & off].sum()), cross=float(d[~same].sum()))


def detect_seed(Rm, s, seed):
    best = (np.inf, None, None)
    for K in range(2, 9):
        c = FU._spectral_cluster_precomputed(s, K, seed=seed)
        r = FU._residual_lsml(Rm, c, loading_scale='unit')
        if r < best[0]:
            best = (r, K, c)
    return best[1], P.canon_from_c(best[2]), best[0]


def norm_laplacian_eigs(s):
    m = s.shape[0]
    deg = s.sum(1) + 1e-12
    dis = 1 / np.sqrt(deg)
    Ln = np.eye(m) - dis[:, None] * s * dis[None, :]
    return np.sort(np.linalg.eigvalsh(Ln))


def score_split(Rm, excl):
    """Eq.15 score s_ij split into terms whose (k, l) avoid `excl` and terms that touch it (i, j outside excl)."""
    m = Rm.shape[0]
    full = np.zeros((m, m)); avoid = np.zeros((m, m))
    ex = np.zeros(m, bool); ex[list(excl)] = True
    for i in range(m):
        for j in range(i + 1, m):
            A = np.abs(Rm[i, j] * Rm - np.outer(Rm[:, j], Rm[i, :]))
            mask = np.ones((m, m), bool)
            mask[[i, j], :] = False; mask[:, [i, j]] = False; np.fill_diagonal(mask, False)
            full[i, j] = full[j, i] = A[mask].sum()
            mk = mask & ~ex[:, None] & ~ex[None, :]
            avoid[i, j] = avoid[j, i] = A[mk].sum()
    return full, avoid


def fit_all(bench, dv, M, s1=None):
    rg = P.L.RankGauss(M, dv.act)
    x2 = rg(M, dv.act)
    if s1 is None:
        s1 = P.head1_score(M, dv.act, dv.off)
    fit = P.head2_fit(x2, s1)
    return x2, s1, fit


def score_flags(bench, dv, sg, k):
    tau, flags, info = P.G.transfer(bench, dv.gap, sg, k, dv.off)
    out = dict(metric=P.metric(bench, flags, dv.lab), tau=tau, tie=info['tie'], achieved=info['achieved'])
    if bench == 'processbench':
        out.update(P.pb_parts(flags, dv.lab))
    return out


def weights_summary(w2):
    w2 = np.asarray(w2)
    return dict(w9=float(w2[9]), w10=float(w2[10]), digits=[float(w2[j]) for j in P.DIGITS],
                digit_mean=float(np.mean(w2[list(P.DIGITS)])), trio=[float(w2[j]) for j in P.TRIO],
                l1=float(np.abs(w2).sum()))


def trio_cross_corr(x2):
    C = np.corrcoef(x2.T)
    others = [j for j in range(16) if j not in P.TRIO]
    within = [abs(C[a, b]) for a in TRIO for b in TRIO if a < b]
    return dict(mean_abs_trio_vs_others=float(np.mean(np.abs(C[np.ix_(TRIO, others)]))),
                mean_abs_within_trio=float(np.mean(within)))


def main():
    t0 = time.time()
    red = json.loads((P.RC / 'part2_placebo.json').read_text())   # only dev fields are read below
    out = {}
    with TemporaryDirectory(dir=P.TMP, prefix='ps-') as tmp:
        _, transform = P.Pos.load_transforms(P.BUNDLE / 'code.zip', Path(tmp))
        for bench in ('processbench', 'prmbench'):
            dv = P.load_dev(bench)
            k = P.G.syncal_count(bench, dv.syn, dv.off)
            arms, meta = P.named_arm_matrices(bench, dv, transform)
            x2o, s1o, fito = fit_all(bench, dv, arms['original'])
            assert np.abs(fito.w2 - dv.z['weights2']).max() < 1e-10
            Ro = cov16(x2o)
            so = FU._score_matrix_lsml(Ro)
            cur = P.curve(x2o)
            assert cur['K'] == fito.K and cur['curve'][fito.K - 2]['part'] == fito.part
            rec = dict(k=k)
            # ---------------- A. the rule on the original matrix
            res = sorted(c['residual'] for c in cur['curve'])
            curve_rows = []
            for c in cur['curve']:
                parts = residual_parts(Ro, P.part_to_c(c['part']))
                curve_rows.append(dict(K=c['K'], residual=c['residual'], within=parts['within'], cross=parts['cross'],
                                       rel_to_best=(c['residual'] - res[0]) / res[0], part=P.pstr(c['part'])))
            rec['curve'] = curve_rows
            rec['chosen'] = dict(K=fito.K, part=P.pstr(fito.part), residual=fito.residual,
                                 runner_up=res[1], rel_gap=(res[1] - res[0]) / res[1], frozen_gap_rel=cur['gap_rel'])
            rec['laplacian_eigs'] = norm_laplacian_eigs(so).tolist()
            # weight decomposition W_i = cross_g * within_g,i
            rec['weight_decomposition'] = [dict(group=g, cross_weight=cw, within=wv, final=[float(fito.w2[i]) for i in g])
                                           for g, cw, wv in zip(fito.groups, fito.cross, fito.within)]
            Cm = np.corrcoef(x2o.T)
            rec['group_mean_within_corr'] = [dict(group=list(g), size=len(g),
                                                  mean_r=float(np.mean([Cm[a, b] for a in g for b in g if a < b]))
                                                  if len(g) > 1 else None, inv_size=1 / len(g)) for g in fito.part]
            rec['corr_col9'] = {P.NAMES[j]: float(Cm[9, j]) for j in range(16) if j != 9}
            rec['corr_col10'] = {P.NAMES[j]: float(Cm[10, j]) for j in range(16) if j != 10}
            # seed dependence of the frozen rule (random_state=42)
            seeds = {}
            t1 = time.time()
            for seed in range(200):
                K, part, r = detect_seed(Ro, so, seed)
                key = f'K{K}:{P.pstr(part)}'
                seeds.setdefault(key, dict(n=0, residual=r))
                seeds[key]['n'] += 1
            K42, part42, _ = detect_seed(Ro, so, 42)
            assert K42 == fito.K and part42 == fito.part
            rec['seed_dependence'] = dict(n_seeds=200, seconds=time.time() - t1,
                                          share_same_as_seed42=seeds.get(f'K{fito.K}:{P.pstr(fito.part)}', {'n': 0})['n'] / 200,
                                          outcomes=dict(sorted(seeds.items(), key=lambda kv: -kv[1]['n'])))
            # trio share of the score matrix (pairs outside the trio)
            full, avoid = score_split(Ro, TRIO)
            assert np.allclose(full, so, atol=1e-10)
            oth = [j for j in range(16) if j not in TRIO]
            iu = [(a, b) for ai, a in enumerate(oth) for b in oth[ai + 1:]]
            share = np.array([(full[a, b] - avoid[a, b]) / full[a, b] for a, b in iu])
            rec['score_trio_share'] = dict(median=float(np.median(share)), min=float(share.min()), max=float(share.max()),
                                           col9_pairs={P.NAMES[b]: float((full[9, b] - avoid[9, b]) / full[9, b])
                                                       for b in oth if b != 9})
            # L-SML on the 13 non-trio columns alone (trio dropped), for comparison with the noise arms
            x13 = x2o[:, oth]
            s13, d13 = P.L.lsml(x13)
            rec['partition_without_trio'] = dict(K=int(d13['K']), part=P.pstr(P.canon(
                [[oth[i] for i in idx] for idx, _ in d13['group_weights']])))
            # alternative partitions on the original matrix: residual and dev metric
            syn_c = P.part_to_c(fito.part)
            alts = {}
            if bench == 'processbench':
                merged = [g for g in fito.part if 9 not in g and 6 not in g] + [(6, 7, 8, 9, 10)]
                alts['syncal_with_9_merged_into_6_7_8_10'] = P.canon(merged)
            rec['alternatives'] = {}
            for name, part in alts.items():
                c = P.part_to_c(part)
                f = P.head2_fit(x2o, s1o, groups=c)
                rp = residual_parts(Ro, c)
                rec['alternatives'][name] = dict(part=P.pstr(part), K=len(part), residual=rp,
                                                 rel_to_syncal=(rp['total'] - fito.residual) / fito.residual,
                                                 **weights_summary(f.w2), **score_flags(bench, dv, f.s2, k))
            # ---------------- B. named arms
            red_b = red['benchmarks'][bench]
            red_dev = {'real_table': red_b['real']['dev'], 'zero_table': red_b['zero']['dev']}
            red_w2 = {'real_table': red_b['real']['w2'], 'zero_table': red_b['zero']['w2']}
            for i, o in enumerate(red_b['permuted']):
                red_dev[f'perm{i:02d}'] = o['dev']; red_w2[f'perm{i:02d}'] = o['w2']
            for o in red_b['noise']:
                key = f"noise{o['seed']}_{o['kind'].replace('noise_', '')}"
                red_dev[key] = o['dev']; red_w2[key] = o['w2']
            base = score_flags(bench, dv, fito.s2, k)
            rec['syncal'] = dict(K=fito.K, part=P.pstr(fito.part), **weights_summary(fito.w2), **base,
                                 **trio_cross_corr(x2o))
            rec['arms'] = {}
            for name, M in arms.items():
                if name == 'original':
                    continue
                x2, s1, fit = fit_all(bench, dv, M)
                sc = score_flags(bench, dv, fit.s2, k)
                c_arm = P.part_to_c(fit.part)
                cur_a = P.curve(x2)
                assert cur_a['K'] == fit.K
                ra = sorted(c['residual'] for c in cur_a['curve'])
                # forced swaps
                f_syn = P.head2_fit(x2, s1, groups=syn_c)
                f_orig = P.head2_fit(x2o, s1o, groups=c_arm)
                arm = dict(K=fit.K, part=P.pstr(fit.part), same_part_as_syncal=bool(fit.part == fito.part),
                           **weights_summary(fit.w2), **sc, delta=sc['metric'] - base['metric'],
                           rel_gap=(ra[1] - ra[0]) / ra[1], curve=[dict(K=c['K'], residual=c['residual'],
                                                                         part=P.pstr(c['part'])) for c in cur_a['curve']],
                           arm_matrix_syncal_partition=dict(**weights_summary(f_syn.w2),
                                                            **score_flags(bench, dv, f_syn.s2, k)),
                           original_matrix_arm_partition=dict(**weights_summary(f_orig.w2),
                                                              **score_flags(bench, dv, f_orig.s2, k),
                                                              residual_on_original=residual_parts(Ro, c_arm)),
                           **trio_cross_corr(x2))
                # parity with the red-team dev numbers (part2_placebo.json, dev fields only)
                arm['redteam_dev_metric'] = red_dev[name]['metric']
                arm['redteam_metric_absdiff'] = abs(red_dev[name]['metric'] - sc['metric'])
                arm['redteam_w2_maxabs'] = float(np.abs(np.asarray(red_w2[name]) - fit.w2).max())
                if name == 'real_table':
                    arm['score_vs_frozen_corrected_maxabs'] = float(np.abs(fit.s2 - dv.fd['score_corrected']).max())
                rec['arms'][name] = arm
                print(bench, name, 'K', fit.K, P.pstr(fit.part), 'metric', round(sc['metric'], 3),
                      'd', round(arm['delta'], 3), '| syn-part on arm', round(arm['arm_matrix_syncal_partition']['metric'], 3),
                      '| arm-part on orig', round(arm['original_matrix_arm_partition']['metric'], 3),
                      '| red diff', round(arm['redteam_metric_absdiff'], 6), round(arm['redteam_w2_maxabs'], 9), flush=True)
            out[bench] = rec
            print(bench, 'chosen', rec['chosen'], flush=True)
            print(bench, 'seed share same as 42', rec['seed_dependence']['share_same_as_seed42'], flush=True)
    out['seconds'] = time.time() - t0
    P.save(P.OUT / 'math.json', out)
    print('done', round(out['seconds'], 1))


if __name__ == '__main__':
    main()
