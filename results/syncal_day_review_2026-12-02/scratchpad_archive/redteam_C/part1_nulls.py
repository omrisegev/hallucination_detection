"""Part 1: paired nulls for corrected_global - syncal_frozen on both TEST sides (and the L-SML vs mean secondary)."""
import json
import sys

import numpy as np

sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
                   '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/redteam_C')
import rt_common as C  # noqa: E402

L, RA, Pos = C.L, C.RA, C.Pos
OUT = {}
SUB = C.SUBSETS


# ---------------------------------------------------------------- PB vectorised F1 pieces
def pb_parts(pred, lab, sub):
    """Per answer: is_err, hit (err & exact), clean_ok (clean & pred=-1); subset index."""
    si = np.array([SUB.index(s) for s in sub])
    is_err = lab >= 0
    hit = is_err & (pred == lab)
    cok = (~is_err) & (pred == -1)
    return si, is_err, hit, cok


def f1_from(hits, ne, cleans, nc):
    """hits, cleans: (..., 4) counts; ne, nc: (4,) totals. Returns (...) F1."""
    ea = 100 * hits / ne
    ca = 100 * cleans / nc
    f = np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-12), 0.)
    return f.mean(-1)


def pb_f1_vec(pred, lab, sub):
    si, is_err, hit, cok = pb_parts(pred, lab, sub)
    ne = np.bincount(si[is_err], minlength=4); nc = np.bincount(si[~is_err], minlength=4)
    h = np.bincount(si, hit.astype(float), minlength=4); c = np.bincount(si, cok.astype(float), minlength=4)
    return float(f1_from(h, ne, c, nc))


def pb_shuffle_null(predA, predB, lab, sub, nlen, draws, seed, stratify_length):
    rng = np.random.default_rng(seed)
    strata = {}
    for i, (s, n) in enumerate(zip(sub, nlen)):
        key = (s, int(n)) if stratify_length else s
        strata.setdefault(key, []).append(i)
    strata = [np.array(v) for v in strata.values()]
    si = np.array([SUB.index(s) for s in sub])
    out = np.zeros(draws)
    for d in range(draws):
        perm = lab.copy()
        for idx in strata:
            perm[idx] = lab[rng.permutation(idx)]
        out[d] = pb_f1_vec(predA, perm, sub) - pb_f1_vec(predB, perm, sub)
    return out


def pb_swap_null(predA, predB, lab, sub, group, draws, seed):
    """Swap the two arms' predictions for all answers of a question group with prob 1/2."""
    u, gi = np.unique(group, return_inverse=True)
    G = len(u)
    si, is_err, hA, cA = pb_parts(predA, lab, sub)
    _, _, hB, cB = pb_parts(predB, lab, sub)
    ne = np.bincount(si[is_err], minlength=4); nc = np.bincount(si[~is_err], minlength=4)

    def by_sg(x):
        M = np.zeros((G, 4)); np.add.at(M, (gi, si), x.astype(float)); return M
    HA, HB, CA, CB = by_sg(hA), by_sg(hB), by_sg(cA), by_sg(cB)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, draws, 2000):
        n = min(2000, draws - start)
        S = rng.integers(0, 2, size=(n, G)).astype(float)
        h1 = HA.sum(0) + S @ (HB - HA); h2 = HB.sum(0) + S @ (HA - HB)
        c1 = CA.sum(0) + S @ (CB - CA); c2 = CB.sum(0) + S @ (CA - CB)
        out.append(f1_from(h1, ne, c1, nc) - f1_from(h2, ne, c2, nc))
    return np.concatenate(out)


# ---------------------------------------------------------------- PRMB pieces
def prm_counts(err, flags, keep, off):
    return L.counts_by_answer(err, flags, keep, off)          # (n, 4) [tp, fp, tn, fn]


def prm_shuffle_null(flagsA, flagsB, lab_ns, draws, seed):
    """Permute the error vectors among KEPT answers (classification != 'correct') with the same step count.
    keep and the flags stay fixed; the official evaluation pool is unchanged."""
    err, keep, off = lab_ns.err, lab_ns.keep, lab_ns.off
    n = np.diff(off)
    akeep = keep[off[:-1]]
    assert all((keep[a:b] == akeep[j]).all() for j, (a, b) in enumerate(zip(off[:-1], off[1:])))
    classes = {}
    for j in np.flatnonzero(akeep):
        classes.setdefault(int(n[j]), []).append(j)
    E, FA, FB = [], [], []
    for Lc, idx in classes.items():
        rows = np.array([np.arange(off[j], off[j] + Lc) for j in idx])
        E.append(err[rows]); FA.append(flagsA[rows]); FB.append(flagsB[rows])
    tot_kept = int(keep.sum()); tot_err = int((err & keep).sum())
    fa_tot = int((flagsA & keep).sum()); fb_tot = int((flagsB & keep).sum())

    def score(tn, ftot):
        fp = tot_err - tn; fn = ftot - tn; tp = tot_kept - tn - fp - fn
        return float(L.official_from_counts(np.array([tp, fp, tn, fn])))
    rng = np.random.default_rng(seed)
    out = np.zeros(draws)
    for d in range(draws):
        tnA = tnB = 0
        for e, fa, fb in zip(E, FA, FB):
            p = rng.permutation(len(e))
            ep = e[p]
            tnA += int((ep & fa).sum()); tnB += int((ep & fb).sum())
        out[d] = score(tnA, fa_tot) - score(tnB, fb_tot)
    # sanity: identity permutation reproduces the observed scores
    tnA0 = sum(int((e & fa).sum()) for e, fa in zip(E, FA)); tnB0 = sum(int((e & fb).sum()) for e, fb in zip(E, FB))
    obs = score(tnA0, fa_tot) - score(tnB0, fb_tot)
    return out, obs


def prm_swap_null(flagsA, flagsB, lab_ns, draws, seed):
    u, gi = np.unique(lab_ns.group, return_inverse=True)
    G = len(u)
    CA = prm_counts(lab_ns.err, flagsA, lab_ns.keep, lab_ns.off).astype(float)
    CB = prm_counts(lab_ns.err, flagsB, lab_ns.keep, lab_ns.off).astype(float)
    GA = np.zeros((G, 4)); np.add.at(GA, gi, CA)
    GB = np.zeros((G, 4)); np.add.at(GB, gi, CB)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, draws, 2000):
        n = min(2000, draws - start)
        S = rng.integers(0, 2, size=(n, G)).astype(float)
        a = GA.sum(0) + S @ (GB - GA); b = GB.sum(0) + S @ (GA - GB)
        out.append(L.official_from_counts(a) - L.official_from_counts(b))
    return np.concatenate(out)


def summarize(null, obs):
    return dict(obs=float(obs), null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)),
                p2_5=float(np.percentile(null, 2.5)), p97_5=float(np.percentile(null, 97.5)),
                share_null_ge_obs=float(np.mean(null >= obs)),
                p_one=float((1 + np.sum(null >= obs)) / (1 + len(null))),
                p_two=float((1 + np.sum(np.abs(null - 0) >= abs(obs))) / (1 + len(null))),
                z_vs_null=float((obs - null.mean()) / null.std(ddof=1)))


def main():
    for bench in ('processbench', 'prmbench'):
        fz = C.frozen(bench, 'test')
        lab = C.labels(bench, 'test')
        assert np.array_equal(fz['uids'], lab.uids) and np.array_equal(fz['off'], lab.off)
        off = lab.off
        rec = dict(n_answers=int(lab.n), n_steps=int(off[-1]), n_groups=int(len(np.unique(lab.group))))
        arms = ('syncal_frozen', 'corrected_global', 'corrected_global_mean')
        flags = {a: fz[a].astype(bool) for a in arms}
        boot = Pos.Boot(lab.group, draws=2000, seed=20261118)
        sc = {}
        for a in arms:
            pred = L.pb_predict(flags[a], off)
            sc[a] = RA.score_flags(lab, flags[a], boot.W, boot.gi, pred)
        metric = 'F1' if bench == 'processbench' else 'PRMScore'
        if bench == 'processbench':
            preds = {a: C.first_flag(flags[a], off) for a in arms}
            vals = {a: C.pb_f1_indep(preds[a], lab.lab, lab.sub) for a in arms}
            for a in arms:
                assert abs(vals[a] - sc[a]['F1']) < 1e-9 and abs(pb_f1_vec(preds[a], lab.lab, lab.sub) - vals[a]) < 1e-9
            rec['opened'] = {a: int((preds[a] >= 0).sum()) for a in arms}
            rec['exact'] = {a: int(((lab.lab >= 0) & (preds[a] == lab.lab)).sum()) for a in arms}
            rec['clean_ok'] = {a: int(((lab.lab < 0) & (preds[a] < 0)).sum()) for a in arms}
            rec['n_err'] = int((lab.lab >= 0).sum()); rec['n_clean'] = int((lab.lab < 0).sum())
        else:
            vals = {a: C.prmscore_indep(lab.err, flags[a], lab.keep) for a in arms}
            for a in arms:
                assert abs(vals[a] - sc[a]['PRMScore']) < 1e-9, (a, vals[a], sc[a]['PRMScore'])
            rec['flags_total'] = {a: int(flags[a].sum()) for a in arms}
            rec['flags_on_kept'] = {a: int((flags[a] & lab.keep).sum()) for a in arms}
            rec['tn_err_flagged'] = {a: int((flags[a] & lab.keep & lab.err).sum()) for a in arms}
            rec['n_kept_steps'] = int(lab.keep.sum()); rec['n_err_kept'] = int((lab.err & lab.keep).sum())
        rec['metric'] = {a: vals[a] for a in arms}
        contrasts = (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean'))
        rec['contrasts'] = {}
        for A_, B_ in contrasts:
            d = sc[A_]['_boot'][metric] - sc[B_]['_boot'][metric]
            obs = vals[A_] - vals[B_]
            assert abs(d[0] - obs) < 1e-9
            cr = dict(obs=float(obs), boot_ci=L.ci(d), boot_share_le0=float(np.mean(d[1:] <= 0)),
                      boot_share_ge0=float(np.mean(d[1:] >= 0)), boot_sd=float(d[1:].std(ddof=1)))
            if bench == 'processbench':
                nlen = np.diff(off)
                pa, pb = C.first_flag(flags[A_], off), C.first_flag(flags[B_], off)
                sh = pb_shuffle_null(pa, pb, lab.lab, lab.sub, nlen, 1000, 11, False)
                shl = pb_shuffle_null(pa, pb, lab.lab, lab.sub, nlen, 1000, 12, True)
                sw = pb_swap_null(pa, pb, lab.lab, lab.sub, lab.group, 10000, 13)
                cr['shuffle_within_subset'] = summarize(sh, obs)
                cr['shuffle_within_subset_x_length'] = summarize(shl, obs)
            else:
                sh, obs2 = prm_shuffle_null(flags[A_], flags[B_], lab, 1000, 21)
                assert abs(obs2 - obs) < 1e-9
                sw = prm_swap_null(flags[A_], flags[B_], lab, 10000, 23)
                cr['shuffle_errvectors_same_length_kept'] = summarize(sh, obs)
            cr['arm_swap_by_group'] = summarize(sw, obs)
            rec['contrasts'][f'{A_}_vs_{B_}'] = cr
        OUT[bench] = rec
        print(bench, json.dumps(rec, indent=1), flush=True)
    (C.SCRATCH / 'part1_nulls.json').write_text(json.dumps(OUT, indent=1))


if __name__ == '__main__':
    main()
