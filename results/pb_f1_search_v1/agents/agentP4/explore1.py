"""LABEL-FREE exploration 1: how Rule C's pseudo-chosen tau depends on pair sub-populations and prefix designs.
Group bootstrap (parent question group, 200 draws, seed 11) gives the SD of tau*. No label is read."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP4')
import design as DG
NB = 200


def boot_mult(groups, rng):
    u, gi = np.unique(groups, return_inverse=True)
    c = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
    return c[gi]


def run(bench, Z, label, dn='k', mask=None, w=None, metric='official', boot=True):
    r = DG.choose(bench, Z, dn, mask, w, metric)
    out = dict(design=label, n_pairs=r['n_pairs'], ess=round(r['ess'], 1), beta=r['beta'], tau=round(r['tau'], 4),
               pseudo=round(r['pseudo_max'], 3), **{k: round(v, 4) for k, v in DG.real_stats(Z, r['tau']).items()})
    if boot:
        rng = np.random.default_rng(11); ts = []
        for _ in range(NB):
            mult = boot_mult(Z['group'], rng)
            ts.append(DG.choose(bench, Z, dn, mask, w, metric, mult=mult)['tau'])
        ts = np.array(ts); out['tau_boot_sd'] = round(float(np.std(ts)), 4); out['tau_boot_q'] = np.round(np.quantile(ts, [.025, .5, .975]), 4).tolist()
    return out


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        Z = DG.load(bench); k = Z['k']; npair = len(k)
        edges = np.quantile(Z['real_n'], [.2, .4, .6, .8]); plen = k + 1
        keepB = Z['parent_first_flag'] > k
        rows = [run(bench, Z, 'RuleC (k, all, official)')]
        rows.append(run(bench, Z, 'V3 only', mask=Z['fam'] == 'V3'))
        rows.append(run(bench, Z, 'V4 only', mask=Z['fam'] == 'V4'))
        rows.append(run(bench, Z, 'keepB: parent first GAP flag > k', mask=keepB))
        rows.append(run(bench, Z, 'not keepB', mask=~keepB))
        med = np.median(plen)
        rows.append(run(bench, Z, f'prefix len <= median ({med:.0f})', mask=plen <= med))
        rows.append(run(bench, Z, f'prefix len > median ({med:.0f})', mask=plen > med))
        rows.append(run(bench, Z, f'prefix len >= real-n 40% edge ({edges[1]:.0f})', mask=plen >= edges[1]))
        for dn in ('k1', 'k2', 'k3', 'full'):
            rows.append(run(bench, Z, f'prefix design {dn}', dn=dn))
        if bench == 'prmbench':
            rows.append(run(bench, Z, 'metric: PRMScore on pseudo-wrong only', metric='prm_wrong_only'))
        R[bench] = rows
        print(bench, f'pairs {npair}, real n edges {edges.tolist()}, prefix len quantiles {np.quantile(plen, [.2, .4, .6, .8]).tolist()}')
        for r in rows: print('  ', json.dumps(r))
    json.dump(R, open(f'{DG.WS}/agentP4/out/EXPLORE1_LABELFREE.json', 'w'), indent=1)
    print(f'{time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
