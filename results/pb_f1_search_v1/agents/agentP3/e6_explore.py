"""LABEL-FREE exploration 6: candidate sets from both heads (GAP on head 1 = f0, GAP on head 2 = fg; intersection,
union), keep iff sg > tau (Rule C's tau procedure re-run on the new candidate set)."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L
R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    npair = ps['npair']; offp = ps['off']; cl_row = np.arange(offp[-1]) < offp[npair]
    fg_p = L.gap_flags(ps['sg'], offp); fg_r = L.gap_flags(real['sg'], real['off'])
    out = {}
    for nm, fp, fr in (('f0', ps['f'], real['f0']), ('gap_sg', fg_p, fg_r), ('inter', ps['f'] & fg_p, real['f0'] & fg_r),
                       ('union', ps['f'] | fg_p, real['f0'] | fg_r)):
        ref = ps['sg'][cl_row & fp]
        cv = [P3.pmetric(bench, fp & (ps['sg'] > P3.qtau(ref, b)), ps) for b in P3.GRID]
        b, m = P3.pick(cv); tau = P3.qtau(ref, b); fl = fr & (real['sg'] > tau)
        pC = L.pb_predict(real['flagsC'], real['off']); pV = L.pb_predict(fl, real['off'])
        out[nm] = dict(beta=b, tau=round(float(tau), 4), pmax=round(m, 3), real_zero=round(P3.zero_share(fl, real['off']), 4),
                       cand_share=round(float(fr.mean()), 4), pred_same_as_C=round(float(np.mean(pV == pC)), 4))
        print(bench, nm, out[nm])
    R[bench] = out
json.dump(R, open(f'{P3.OUT}/E6_EXPLORE.json', 'w'), indent=1)
