"""LABEL-FREE exploration 16: IB = INTER kept flags (V1) | first GAP flag of each answer opened by Rule C's max gate.
PB prediction = B1LOC's; PRMB flags = INTER's + earliest GAP flags. Prefix pseudo-metric and real-dev stats."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
import rules as RU
L = P3.L
LF = json.load(open(f'{P3.OUT}/RULES_P3_LABELFREE.json'))
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    tC, tI = LF[bench]['RuleC']['tau'], LF[bench]['V1']['tau']
    def ib(f0, sg, off):
        I = f0 & L.gap_flags(sg, off); kC = f0 & (sg > tC); opC = RU.any_per_answer(kC, off)
        return (I & (sg > tI)) | (RU.first_flag_mask(f0, off) & L.expand(opC, off))
    flp = ib(ps['f'], ps['sg'], ps['off']); flr = ib(real['f0'], real['sg'], real['off'])
    R3 = np.load(f'{P3.OUT}/RULES_P3_{bench}.npz')
    pC = L.pb_predict(R3['flagsC'], real['off']); p = L.pb_predict(flr, real['off'])
    b1 = RU.rule_V3(real['f0'], real['sg'], real['off'], tC); pb1 = L.pb_predict(b1, real['off'])
    print(bench, 'IB pseudo %.3f (C %.3f, INTER %.3f)' % (P3.pmetric(bench, flp, ps), LF[bench]['RuleC']['pseudo'], LF[bench]['V1']['pseudo']),
          'B1LOC@tauC pseudo %.3f' % P3.pmetric(bench, RU.rule_V3(ps['f'], ps['sg'], ps['off'], tC), ps),
          '| real zero %.4f flags %d (C %d, INTER %d, B1LOC@tauC %d) pred==B1LOC@tauC %.4f pred==C %.4f' % (
              P3.zero_share(flr, real['off']), flr.sum(), R3['flagsC'].sum(), R3['V1'].sum(), b1.sum(), np.mean(p == pb1), np.mean(p == pC)))
