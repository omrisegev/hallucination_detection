"""agentP3 FROZEN rules (LABEL-FREE). Computes the three pre-declared variants on the real dev answers. Thresholds come
from the matched-prefix pseudo-benchmark of Rule C (agentS2 pseudo.py pairs, rebuilt by p3lib.build with parity asserts
against agentS2's stored pseudo arrays). No gold label (Cd.lab, Cd.err, Cd.y_ans, wrong_step, clean_step, keep, cls) is read.

Notation per answer: f0 = GAP flags of head 1 (s0); sg = head 2 (oriented, higher = more suspicious); GAP() = the frozen
L.gap_flags; first(f) = the earliest flagged step of an answer; any(f) = the answer has at least one flag.
  Rule C : keepC = f0 & (sg > tauC)                                   (re-derived; asserted equal to agentS2 flagsC)
  V1 INTER   : I = f0 & GAP(sg);  keepI = I & (sg > tauI);  flags = keepI
  V2 IB      : open = any(keepC);  flags = keepI | (first(f0) & open)
  V3 IB-MEAN : m = mean of sg over the answer's f0 flags;  open = m > tmean;  flags = (keepI | first(f0)) & open
tauC, tauI: (1 - beta) quantile of sg over the candidate-flagged (f0 for C, I for V1) pseudo-clean steps; beta = argmax of
the pseudo-metric of that rule on the .01 grid, ties -> largest beta (Rule C's procedure).
tmean: (1 - b) quantile of m over the pseudo-clean answers; b = argmax of the pseudo-metric of V3 (with tauI fixed) on the
.01 grid, ties -> largest b. V2 has no new parameter (tauC, tauI as chosen above).
Pseudo-metric = agentS2 pseudo_metric: PB style (average over the 4 subsets of HM(exact hit of k, 0 flags on pseudo-clean))
or PRMScore style (error step = k)."""
import sys, json, pickle, hashlib, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L


def first_flag_mask(f, off):
    m = np.zeros(len(f), bool); p = L.pb_predict(f, off); ok = p >= 0; m[off[:-1][ok] + p[ok]] = True; return m


def any_per_answer(f, off):
    return np.add.reduceat(f.astype(int), off[:-1]) > 0


def mean_over_flags(sg, f, off):
    s = np.add.reduceat(np.where(f, sg, 0.), off[:-1]); c = np.add.reduceat(f.astype(int), off[:-1])
    return np.where(c > 0, s / np.maximum(c, 1), -np.inf)


def inter_cand(f0, sg, off): return f0 & L.gap_flags(sg, off)
def rule_C(f0, sg, off, tC): return f0 & (sg > tC)
def rule_V1(f0, sg, off, tI): return inter_cand(f0, sg, off) & (sg > tI)
def rule_V2(f0, sg, off, tC, tI):
    return rule_V1(f0, sg, off, tI) | (first_flag_mask(f0, off) & L.expand(any_per_answer(rule_C(f0, sg, off, tC), off), off))
def rule_V3(f0, sg, off, tI, tm):
    op = mean_over_flags(sg, f0, off) > tm
    return (rule_V1(f0, sg, off, tI) | first_flag_mask(f0, off)) & L.expand(op, off)


def pick_curve(bench, ps, ref, make):
    curve = [P3.pmetric(bench, make(P3.qtau(ref, b)), ps) for b in P3.GRID]
    b, m = P3.pick(curve); return b, float(P3.qtau(ref, b)), m, curve


def main():
    RES = {}
    for bench in ('processbench', 'prmbench'):
        Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
        offp, offr, sgp, sgr, fp = ps['off'], real['off'], ps['sg'], real['sg'], ps['f']
        cl_row = np.arange(offp[-1]) < offp[ps['npair']]; cl_ans = ps['kerr'] < 0
        bC, tC, mC, cC = pick_curve(bench, ps, sgp[cl_row & fp], lambda t: rule_C(fp, sgp, offp, t))
        flC = rule_C(real['f0'], sgr, offr, tC); assert np.array_equal(flC, real['flagsC']), 'Rule C parity failed'
        Ip = inter_cand(fp, sgp, offp)
        b1, tI, m1, c1 = pick_curve(bench, ps, sgp[cl_row & Ip], lambda t: rule_V1(fp, sgp, offp, t))
        m2 = P3.pmetric(bench, rule_V2(fp, sgp, offp, tC, tI), ps)
        mp = mean_over_flags(sgp, fp, offp)
        b3, tm, m3, c3 = pick_curve(bench, ps, mp[cl_ans], lambda t: rule_V3(fp, sgp, offp, tI, t))
        fl = dict(V1=rule_V1(real['f0'], sgr, offr, tI), V2=rule_V2(real['f0'], sgr, offr, tC, tI), V3=rule_V3(real['f0'], sgr, offr, tI, tm))
        pC = L.pb_predict(flC, offr)
        info = dict(RuleC=dict(beta=bC, tau=tC, pseudo=mC), V1=dict(beta=b1, tauI=tI, pseudo=m1),
                    V2=dict(tauC=tC, tauI=tI, pseudo=m2), V3=dict(b=b3, tmean=tm, tauI=tI, pseudo=m3))
        for k, v in fl.items():
            p = L.pb_predict(v, offr)
            info[k].update(real_zero_flag_share=P3.zero_share(v, offr), real_flags=int(v.sum()), real_flags_RuleC=int(flC.sum()),
                           real_pred_same_as_RuleC=float(np.mean(p == pC)), real_pred_later=int(np.sum((p > pC) & (pC >= 0))),
                           real_pred_earlier=int(np.sum((p < pC) & (p >= 0))), real_closed_vs_C=int(np.sum((p < 0) & (pC >= 0))),
                           real_opened_vs_C=int(np.sum((p >= 0) & (pC < 0))),
                           flags_sha16=hashlib.sha256(np.packbits(v).tobytes()).hexdigest()[:16])
        RES[bench] = info
        np.savez_compressed(f'{P3.OUT}/RULES_P3_{bench}.npz', uids=real['uids'], flagsC=flC, V1=fl['V1'], V2=fl['V2'], V3=fl['V3'],
                            curve_C=np.array(cC), curve_V1=np.array(c1), curve_V3=np.array(c3))
        print(bench, json.dumps(P3.RA.rnd(info, 4)))
    json.dump(P3.RA.rnd(RES, 6), open(f'{P3.OUT}/RULES_P3_LABELFREE.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
