"""LABEL-FREE. Applies the three frozen agentP1 location readouts to the real dev answers of both benchmarks and saves the
flags (out/RULES_P1_<bench>.npz); also the label-free synthetic evidence for the three readouts with a group bootstrap
over the children's question groups (1,000 draws, seed 20261122). No gold label is read.

  V1 CPG : t* = single mean-shift change point of head 2 (sg) over the whole answer; report t* if t* < C0 and sg[t*] > tau,
           else C0.
  V2 CPP : change point of head 1 (s0) inside steps 0..C0 (onset of the rise that reaches C0); C0 = 0 -> 0.
  V3 MIN : min(V1, V2).
C0 = Rule C's report (earliest GAP flag with sg > tau). Open / closed = Rule C exactly. Flags = Rule C's flags + {r}.
"""
import sys, json, time, hashlib, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentP1')
import p1_lib as P1

FILTS = ('none', 'gap_ge_k', 'surv_ge_k', 'par_closed')
VARS = ('V1_CPG', 'V2_CPP', 'V3_MIN')


def variant_reports(s, f, g, off, tau):
    c0 = P1.reports('C0', s, f, g, off, tau)
    v1 = P1.reports2('CPgG', s, f, g, off, tau, {'thr': tau})
    v2 = P1.reports2('CPsP', s, f, g, off, tau)
    v3 = np.where(c0 >= 0, np.minimum(v1, v2), -1)
    assert ((v1 <= c0) & (v2 <= c0) & ((c0 >= 0) == (v1 >= 0)) & ((c0 >= 0) == (v2 >= 0))).all()
    return {'C0': c0, 'V1_CPG': v1, 'V2_CPP': v2, 'V3_MIN': v3}


def main():
    t0 = time.time(); SUM = {}; rng = np.random.default_rng(20261122)
    for bench in ('processbench', 'prmbench'):
        U = P1.setup(bench); B, Cd, tau = U['B'], U['Cd'], U['tau']
        s0, f0, sg = B['s0'], B['f0'], B['sgC']; fK = f0 & (sg > tau)
        rr = variant_reports(s0, f0, sg, Cd.off, tau)
        flags = {v: P1.flags_from_report(fK, Cd.off, rr[v]) for v in VARS}
        for v in VARS: assert np.array_equal(P1.L.pb_predict(flags[v], Cd.off), rr[v])
        assert np.array_equal(P1.flags_from_report(fK, Cd.off, rr['C0']), U['flagsC'])
        op = rr['C0'] >= 0
        out = dict(tau=tau, real_open_share=float(op.mean()), rule_c_flags=int(fK.sum()),
                   real={v: dict(changed_share_of_open=float(np.mean(rr[v][op] != rr['C0'][op])),
                                 mean_backoff_open=float(np.mean((rr['C0'] - rr[v])[op])), added_flags=int((flags[v] & ~fK).sum()))
                         for v in VARS})
        # synthetic evidence + group bootstrap over parent question groups
        c0p = rr['C0']; firstF = np.array([np.flatnonzero(f0[a:b])[0] for a, b in zip(Cd.off[:-1], Cd.off[1:])])
        syn = {}
        for V, c in U['ch'].items():
            k, pj, off = c['k'], c['pj'], c['off']
            rc = variant_reports(c['s'], c['f'], c['g'], off, tau); opc = rc['C0'] >= 0
            filt = {'none': np.ones(len(k), bool), 'gap_ge_k': firstF[pj] >= k, 'surv_ge_k': (c0p[pj] >= k) | (c0p[pj] < 0),
                    'par_closed': c0p[pj] < 0}
            grp = Cd.group[pj]; ug, gi = np.unique(grp, return_inverse=True)
            Wb = np.vstack([np.ones(len(ug))] + [np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(1000)])
            cells = {}
            for v in VARS:
                for a, m in filt.items():
                    mo = m & opc
                    hn = np.bincount(gi[mo], (rc[v][mo] == k[mo]).astype(float), len(ug)); h0 = np.bincount(gi[mo], (rc['C0'][mo] == k[mo]).astype(float), len(ug))
                    nn = np.bincount(gi[mo], None, len(ug)); d = 100 * (Wb @ (hn - h0)) / np.maximum(Wb @ nn, 1)
                    cells[f'{v}|{a}'] = dict(d_hit=float(d[0]), ci=P1.L.ci(d), hit_C0=float(100 * h0.sum() / max(nn.sum(), 1)),
                                             n_open=int(mo.sum()), gains=int(np.sum((rc[v][mo] == k[mo]) & (rc['C0'][mo] != k[mo]))),
                                             losses=int(np.sum((rc[v][mo] != k[mo]) & (rc['C0'][mo] == k[mo]))))
            syn[V] = dict(n_children=int(len(k)), child_open=float(opc.mean()),
                          changed_share_of_open={v: float(np.mean(rc[v][opc] != rc['C0'][opc])) for v in VARS}, cells=cells)
        out['synthetic'] = syn
        SUM[bench] = out
        np.savez_compressed(f'{WS}/agentP1/out/RULES_P1_{bench}.npz', uids=Cd.uids, tau=tau, C0=rr['C0'],
                            **{f'rep_{v}': rr[v] for v in VARS}, **{f'flags_{v}': flags[v] for v in VARS}, flagsC=fK)
        print(bench, json.dumps(P1.RA.rnd({k_: v_ for k_, v_ in out.items() if k_ != 'synthetic'}, 4)))
        for V in ('V3', 'V4'):
            for v in VARS:
                print(' ', V, v, ' '.join(f"{a}:{out['synthetic'][V]['cells'][f'{v}|{a}']['d_hit']:+.1f}{np.round(out['synthetic'][V]['cells'][f'{v}|{a}']['ci'], 1).tolist()}" for a in FILTS))
    SUM['seconds'] = round(time.time() - t0, 1)
    json.dump(P1.RA.rnd(SUM, 5), open(f'{WS}/agentP1/out/RULES_P1_LABELFREE.json', 'w'), indent=1)
    for fn in ('p1_lib.py', 'p2_rules.py'):
        print(fn, hashlib.sha256(open(f'{WS}/agentP1/{fn}', 'rb').read()).hexdigest())
    for bench in ('processbench', 'prmbench'):
        Z = np.load(f'{WS}/agentP1/out/RULES_P1_{bench}.npz')
        print(bench, {v: hashlib.sha256(np.packbits(Z[f'flags_{v}']).tobytes()).hexdigest()[:16] for v in VARS})
    print('seconds', SUM['seconds'])


if __name__ == '__main__':
    main()
