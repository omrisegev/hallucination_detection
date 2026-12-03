"""LABEL-FREE exploration 13: (c) Rule C AND the sC answer gate. (i) components separately calibrated by the pseudo-benchmark
(Rule C's beta; agentS2 rule-A stratified sC thresholds, alpha chosen by agentS2 pseudo.py); (ii) jointly calibrated
(beta, alpha) on the .02 grid with the same stratified sC thresholds. Pseudo-metric and real-dev changes vs Rule C."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L, PS = P3.L, P3.PS
G2 = np.round(np.arange(0, 1.0001, .02), 2)
SA = json.load(open(f'{P3.WS}/agentS2/out/PSEUDO_LABELFREE.json'))
R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    offp, offr = ps['off'], real['off']; f = ps['f']; sg = ps['sg']; sA = ps['sA']; isw = ps['kerr'] >= 0
    cl = np.arange(offp[-1]) < offp[ps['npair']]; ref = sg[cl & f]
    nC = real['n']; edges = np.quantile(nC, [.2, .4, .6, .8]); stP = PS.strata(ps['len'], edges); stR = PS.strata(nC, edges)
    tC = P3.qtau(ref, .51 if bench == 'processbench' else .46)
    def andrule(fl, s, off, tau, al, st, sAx):
        t = PS.strat_thresholds(sA[~isw], stP[~isw], al, 5); return fl & (s > tau) & L.expand(sAx > t[st], off)
    alA = SA[bench]['rules']['A']['alpha']
    pm_sep = P3.pmetric(bench, andrule(f, sg, offp, tC, alA, stP, sA), ps)
    fl_sep = andrule(real['f0'], real['sg'], offr, tC, alA, stR, real['sC'])
    best = (-1, None)
    for bt in G2:
        tau = P3.qtau(ref, bt)
        for al in G2:
            v = P3.pmetric(bench, andrule(f, sg, offp, tau, al, stP, sA), ps)
            if v > best[0] + 1e-12 or (abs(v - best[0]) <= 1e-12 and (bt, al) > best[1]): best = (v, (float(bt), float(al)))
    bt, al = best[1]; fl_joint = andrule(real['f0'], real['sg'], offr, P3.qtau(ref, bt), al, stR, real['sC'])
    pC = L.pb_predict(real['flagsC'], offr)
    def chg(fl):
        p = L.pb_predict(fl, offr); return dict(zero=round(P3.zero_share(fl, offr), 4), closed=int(np.sum((p < 0) & (pC >= 0))),
                                               opened=int(np.sum((p >= 0) & (pC < 0))), moved=int(np.sum((p != pC) & (p >= 0) & (pC >= 0))), flags=int(fl.sum()))
    R[bench] = dict(separate=dict(alphaA=alA, pseudo=round(pm_sep, 3), **chg(fl_sep)), joint=dict(beta_alpha=best[1], pseudo=round(best[0], 3), **chg(fl_joint)),
                    RuleC_pseudo=round(P3.pmetric(bench, f & (sg > tC), ps), 3))
    print(bench, json.dumps(R[bench]))
json.dump(R, open(f'{P3.OUT}/E13_CAND.json', 'w'), indent=1)
