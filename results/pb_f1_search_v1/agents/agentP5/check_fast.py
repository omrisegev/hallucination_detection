"""LABEL-FREE: fast interval curves == frozen choose_tau curves on the reference sg and two other scores."""
import sys, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
for bench in ('processbench', 'prmbench'):
    c = P.build(bench); sgP = c['sgP0']
    rng = np.random.default_rng(1)
    for sc in (sgP, sgP + rng.normal(0, .5, len(sgP)), -sgP):
        be, tau, cv = P.choose_tau(bench, sc, c['f'], c['off'], c['kerr'], c['sub'], c['npair'])
        fp = P.FastPseudo(c, sc); be2, tau2, mx2, cv2 = fp.choose()
        print(bench, be, be2, round(tau, 6), round(tau2, 6), 'maxabs curve diff', float(np.abs(cv - cv2).max()))
