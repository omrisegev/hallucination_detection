"""LABEL-FREE exploration 8: (i) INTER-open-only (agreement decides open/close, Rule C's flags give the location);
(ii) rank-agreement candidates (GAP(s0) flag that is also among the top-|GAP(s0)| steps of sg in its answer);
(iii) real-dev description of INTER's 'later' moves (positions, s0/sg ranks) - no labels."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L


def topk_same_count(score, f, off):
    """per answer: top-|f| steps of score."""
    k = np.add.reduceat(f.astype(int), off[:-1]); return L.topk_flags(score, off, k)


def calib(bench, fp, sg, ps, cl_row):
    ref = sg[cl_row & fp]
    cv = [P3.pmetric(bench, fp & (sg > P3.qtau(ref, b)), ps) for b in P3.GRID]
    b, m = P3.pick(cv); return b, m, P3.qtau(ref, b)


R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    npair = ps['npair']; offp = ps['off']; offr = real['off']; cl_row = np.arange(offp[-1]) < offp[npair]
    sgp, sgr = ps['sg'], real['sg']
    Ip = ps['f'] & L.gap_flags(sgp, offp); Ir = real['f0'] & L.gap_flags(sgr, offr)
    bC, mC, tC = calib(bench, ps['f'], sgp, ps, cl_row); bI, mI, tI = calib(bench, Ip, sgp, ps, cl_row)
    # (i) INTER-open-only
    def v2(f0, I, sg, off):
        keepC = f0 & (sg > tC); keepI = I & (sg > tI)
        op = np.add.reduceat(keepI.astype(int), off[:-1]) > 0
        return (keepC | keepI) & L.expand(op, off)
    fl2p = v2(ps['f'], Ip, sgp, offp); fl2r = v2(real['f0'], Ir, sgr, offr)
    pC = L.pb_predict(real['flagsC'], offr); p2 = L.pb_predict(fl2r, offr)
    out = dict(C=dict(beta=bC, pmax=round(mC, 3)), INTER=dict(beta=bI, pmax=round(mI, 3)),
               V2_open_only=dict(pmetric=round(P3.pmetric(bench, fl2p, ps), 3), real_zero=round(P3.zero_share(fl2r, offr), 4),
                                 pred_same_as_C=round(float(np.mean(p2 == pC)), 4), flags=int(fl2r.sum()), flagsC=int(real['flagsC'].sum())))
    # (ii) rank agreement
    Kp = ps['f'] & topk_same_count(sgp, ps['f'], offp); Kr = real['f0'] & topk_same_count(sgr, real['f0'], offr)
    bK, mK, tK = calib(bench, Kp, sgp, ps, cl_row); flKr = Kr & (sgr > tK)
    out['rank_agree'] = dict(beta=bK, pmax=round(mK, 3), real_zero=round(P3.zero_share(flKr, offr), 4),
                             pred_same_as_C=round(float(np.mean(L.pb_predict(flKr, offr) == pC)), 4))
    # (iii) INTER later moves on real dev
    flIr = Ir & (sgr > tI); pI = L.pb_predict(flIr, offr); n = real['n']
    later = np.flatnonzero((pI > pC) & (pC >= 0))
    relC = pC[later] / np.maximum(n[later] - 1, 1); relI = pI[later] / np.maximum(n[later] - 1, 1)
    inGs = []; s0rank = []
    for j in later:
        a, b = offr[j], offr[j + 1]; st = a + pC[j]
        inGs.append(bool(Ir[st])); s0rank.append(int((real['s0'][a:b] > real['s0'][st]).sum()))
    out['real_later_moves'] = dict(n=len(later), mean_rel_pos_C=round(float(relC.mean()), 3), mean_rel_pos_INTER=round(float(relI.mean()), 3),
                                   INTER_at_last_step_share=round(float(np.mean(pI[later] == n[later] - 1)), 3),
                                   C_at_last_step_share=round(float(np.mean(pC[later] == n[later] - 1)), 3),
                                   C_step_in_GAPsg_share=round(float(np.mean(inGs)), 3),
                                   C_step_is_top_s0_share=round(float(np.mean(np.array(s0rank) == 0)), 3),
                                   mean_len=round(float(n[later].mean()), 2), all_mean_len=round(float(n.mean()), 2))
    allopen = pC >= 0
    out['real_C_open_last_step_share'] = round(float(np.mean(pC[allopen] == n[allopen] - 1)), 3)
    R[bench] = out
    print(bench, json.dumps(out))
json.dump(R, open(f'{P3.OUT}/E8_EXPLORE.json', 'w'), indent=1)
