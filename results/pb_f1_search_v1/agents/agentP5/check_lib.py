"""LABEL-FREE checks of p5lib against agentS2's frozen artifacts (pseudo_sg, pseudo_flags, flagsC, beta, tau)."""
import sys, time, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
t0 = time.time(); R = {}
for bench in ('processbench', 'prmbench'):
    c = P.build(bench)
    Cd = c['Cd']
    assert not any(hasattr(Cd, k) for k in P.LABEL_ATTRS)
    Z = np.load(f'{P.WS}/agentS2/out/RULES_{bench}.npz')
    sign = 1. if np.corrcoef(c['sg0'], c['s0'])[0, 1] >= 0 else -1.
    ok_sg = np.array_equal(sign * c['sgP0'], Z['pseudo_sg']); ok_f = np.array_equal(c['f'], Z['pseudo_flags'])
    # fast metric == frozen metric
    rng = np.random.default_rng(0); eq = []
    for _ in range(5):
        fl = c['f'] & (rng.random(len(c['f'])) < rng.random())
        eq.append(abs(P.pmetric(bench, fl, c['off'], c['kerr'], c['sub']) - P.PS.pseudo_metric(bench, fl, c['off'], c['kerr'], c['sub'])) < 1e-9)
    be, tau, cv = P.choose_tau(bench, sign * c['sgP0'], c['f'], c['off'], c['kerr'], c['sub'], c['npair'])
    flr = c['f0'] & (sign * c['sg0'] > tau)
    # RankGauss parity
    rg = P.RGc(c['raw'], Cd.act); G = rg(c['raw'], Cd.act); Gam = c['AM'].rg(c['raw'], Cd.act)
    R[bench] = dict(ok_sg=bool(ok_sg), ok_flags=bool(ok_f), metric_eq=bool(all(eq)), beta=be, tau=tau, pmax=float(cv.max()),
                    flags_eq_ruleC=bool(np.array_equal(flr, Z['flagsC'])), rg_maxabs=float(np.abs(G - Gam).max()),
                    raw_nan=int(np.isnan(c['raw']).sum()), rawc_nan=int(np.isnan(c['rawc']).sum()), raww_nan=int(np.isnan(c['raww']).sum()),
                    gmeta=c['AM'].gmeta, Wg=np.round(c['AM'].Wg, 4).tolist(), n_steps=int(Cd.off[-1]), n_pseudo_steps=int(c['off'][-1]))
    print(bench, json.dumps(R[bench]), round(time.time() - t0, 1), flush=True)
json.dump(R, open(f'{P.WS}/agentP5/out/CHECK_LIB.json', 'w'), indent=1)
