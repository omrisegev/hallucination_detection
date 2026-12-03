"""LABEL-FREE exploration 2: length x contamination-proxy table, flag-rate realism, length-matched weights, low-risk
parents, clean/err pseudo accuracies at tau*. No label is read."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP4')
import design as DG
from explore1 import run


def strata(x, edges):
    return np.searchsorted(edges, x)


def len_weights(Z, plen, mask):
    """w = share of real answers in the real-n quintile stratum / share of included pairs in that stratum (by prefix length)."""
    edges = np.quantile(Z['real_n'], [.2, .4, .6, .8]); sr = strata(Z['real_n'], edges); sp = strata(plen, edges)
    pr = np.bincount(sr, minlength=5) / len(sr); pp = np.bincount(sp[mask], minlength=5) / mask.sum()
    w = np.where(pp[sp] > 0, pr[sp] / np.maximum(pp[sp], 1e-12), 0.)
    return w, pr, pp


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        Z = DG.load(bench); k = Z['k']; plen = k + 1; keepB = Z['parent_first_flag'] > k; med = np.median(plen)
        rows = []
        for ln, lm in (('short', plen <= med), ('long', plen > med)):
            for cn, cm in (('keepB', keepB), ('notB', ~keepB)):
                rows.append(run(bench, Z, f'{ln} & {cn}', mask=lm & cm))
        # low-risk parents by the label-free answer score sC (below the real-pool median / tercile)
        for q in (.5, 1 / 3):
            t = np.quantile(Z['real_sC'], q)
            rows.append(run(bench, Z, f'parent sC <= real q{q:.2f}', mask=Z['parent_sC'] <= t))
        # length-matched weights (prefix design k), all pairs and keepB pairs
        for nm, m in (('all', np.ones(len(k), bool)), ('keepB', keepB)):
            w, pr, pp = len_weights(Z, plen, m)
            r = run(bench, Z, f'length-matched weights ({nm})', mask=m, w=w)
            r['real_strata_share'] = np.round(pr, 3).tolist(); r['pair_strata_share'] = np.round(pp, 3).tolist(); rows.append(r)
        # flag-rate realism (label-free): GAP flags per step and per answer; sg of flagged steps
        o = Z['real_off']; f0 = Z['real_f0']; sg = Z['real_sg']; n = Z['real_n']
        real = dict(flags_per_answer=float(f0.sum() / len(n)), flag_rate=float(f0.mean()), sg_flagged_q=np.round(np.quantile(sg[f0], [.25, .5, .75]), 3).tolist(),
                    M_q=np.round(np.quantile(np.maximum.reduceat(np.where(f0, sg, -np.inf), o[:-1]), [.25, .5, .75]), 3).tolist())
        ps = {}
        for side in ('c', 'w'):
            f = Z[f'k_{side}_f']; s = Z[f'k_{side}_sg']; oo = DG.offs(plen)
            d = dict(flags_per_answer=float(f.sum() / len(k)), flag_rate=float(f.mean()), sg_flagged_q=np.round(np.quantile(s[f], [.25, .5, .75]), 3).tolist(),
                     M_q=np.round(np.quantile(np.maximum.reduceat(np.where(f, s, -np.inf), oo[:-1]), [.25, .5, .75]), 3).tolist())
            if side == 'w':
                err = np.zeros(oo[-1], bool); err[oo[:-1] + k] = True
                d['flags_on_valid_per_answer'] = float((f & ~err).sum() / len(k)); d['share_with_flag_at_k'] = float(f[err].mean())
                d['sg_k_q'] = np.round(np.quantile(s[err], [.25, .5, .75]), 3).tolist()
            ps[side] = d
        # pseudo clean / err accuracies at Rule C tau (PB only)
        extra = {}
        if bench == 'processbench':
            r = DG.choose(bench, Z); i = int(np.argmin(np.abs(r['T'] - r['tau'])))
            extra = dict(ruleC_pseudo_err_acc=float(r['ea'][i]), ruleC_pseudo_clean_acc=float(r['ca'][i]))
            for ln, lm in (('short', plen <= med), ('long', plen > med)):
                F1, EA, CA = DG.pb_curve(Z, 'k', lm, np.ones(len(k)), [r['tau']])
                extra[f'{ln}_at_ruleC_tau'] = dict(F1=float(F1[0]), err_acc=float(EA[0]), clean_acc=float(CA[0]))
        R[bench] = dict(rows=rows, flag_realism=dict(real=real, pseudo_clean=ps['c'], pseudo_wrong=ps['w']), extra=extra)
        print(bench)
        for r in rows: print('  ', json.dumps(r))
        print('  real', json.dumps(real)); print('  pseudo_clean', json.dumps(ps['c'])); print('  pseudo_wrong', json.dumps(ps['w']))
        print('  extra', json.dumps(extra))
    json.dump(R, open(f'{DG.WS}/agentP4/out/EXPLORE2_LABELFREE.json', 'w'), indent=1)
    print(f'{time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
