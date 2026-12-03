"""LABEL-FREE exploration 3: matched-length bracket check of M = max sg over GAP flags (real pool vs pseudo-clean vs
pseudo-wrong), implied mixing share per length stratum, per-subset length weights (PB), bagged taus. No label is read."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP4')
import design as DG
from explore1 import run
from explore2 import strata, len_weights


def Mvals(f, sg, lens):
    o = DG.offs(lens); return np.maximum.reduceat(np.where(f, sg, -np.inf), o[:-1])


def sub_len_weights(Z, plen, mask):
    edges = np.quantile(Z['real_n'], [.2, .4, .6, .8]); sr = strata(Z['real_n'], edges); sp = strata(plen, edges)
    w = np.zeros(len(plen))
    for s in DG.SUBSETS:
        mr = Z['real_sub'] == s; mp = mask & (Z['sub'] == s)
        pr = np.bincount(sr[mr], minlength=5) / mr.sum(); pp = np.bincount(sp[mp], minlength=5) / mp.sum()
        ws = np.where(pp[sp] > 0, pr[sp] / np.maximum(pp[sp], 1e-12), 0.)
        w[mp] = ws[mp]
    return w


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        Z = DG.load(bench); k = Z['k']; plen = k + 1
        edges = np.quantile(Z['real_n'], [.2, .4, .6, .8])
        Mr = Mvals(Z['real_f0'], Z['real_sg'], Z['real_n']); sr = strata(Z['real_n'], edges)
        out = dict(edges=edges.tolist(), strata={})
        for dn in ('k', 'full'):
            e = Z[f'{dn}_e']; Mc = Mvals(Z[f'{dn}_c_f'], Z[f'{dn}_c_sg'], e + 1); Mw = Mvals(Z[f'{dn}_w_f'], Z[f'{dn}_w_sg'], e + 1)
            sp = strata(e + 1, edges); rows = []
            for s in range(5):
                m = sp == s; mr = sr == s
                if m.sum() < 20: rows.append(dict(stratum=s, n_pairs=int(m.sum()))); continue
                a, b, c = Mr[mr].mean(), Mc[m].mean(), Mw[m].mean()
                rows.append(dict(stratum=s, n_real=int(mr.sum()), n_pairs=int(m.sum()), M_real=round(float(a), 3), M_pc=round(float(b), 3),
                                 M_pw=round(float(c), 3), implied_wrong_share=round(float((a - b) / (c - b)), 3) if c != b else None,
                                 M_real_med=round(float(np.median(Mr[mr])), 3), M_pc_med=round(float(np.median(Mc[m])), 3), M_pw_med=round(float(np.median(Mw[m])), 3)))
            out['strata'][dn] = rows
        rows = []
        rows.append(run(bench, Z, 'RuleC'))
        w, _, _ = len_weights(Z, plen, np.ones(len(k), bool)); rows.append(run(bench, Z, 'length-matched (global strata)', w=w))
        if bench == 'processbench':
            w2 = sub_len_weights(Z, plen, np.ones(len(k), bool)); rows.append(run(bench, Z, 'length-matched within subset', w=w2))
        for dn in ('k1', 'k2', 'full'):
            w, _, _ = len_weights(Z, Z[f'{dn}_e'] + 1, np.ones(len(k), bool)); rows.append(run(bench, Z, f'length-matched, prefix design {dn}', dn=dn, w=w))
        out['rows'] = rows
        R[bench] = out
        print(bench, 'edges', edges.tolist())
        for dn, rr in out['strata'].items():
            print('  bracket', dn)
            for r in rr: print('    ', json.dumps(r))
        for r in rows: print('  ', json.dumps(r))
    json.dump(R, open(f'{DG.WS}/agentP4/out/EXPLORE3_LABELFREE.json', 'w'), indent=1)
    print(f'{time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
