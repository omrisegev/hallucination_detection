"""Label-free: recompute TELE16 L-SML R0 head (SynCal head 1) score s1 and GAP flags on VPPO Stage A B-self telemetry,
with the frozen run_any.py stage 3. Check against stored EVERY_WRONG_vppo_self.npz (gap, score G)."""
import sys, numpy as np
sys.path.insert(0, '/home/user/wt_sc/results/syncal_simple_frozen_v1_2026-12-03')
import run_any as R
F = R.F
D = '/mnt/user-data/uploads/hd_collection_data/vppo_first_error_v1/'
f = R.load_steps(D + 'telemetry_self/steps_gate2e-6/STEPS_processbench_C_gate2e-6.npz')
c = R.make_pool('processbench', f)
fit = R.stage3(c)
raw, act, off = fit['raw'], c['act'], c['off']
s1 = F.r0_cols(raw, act, off) @ fit['weights1']
gap = F.gap_flags(s1, off)
G = F.rankgauss(F.center_trio(raw, off, fit['table']), act, fit['refsc']) @ fit['weights_corrected']
E = np.load(D + 'syncal_self/EVERY_WRONG_vppo_self.npz')
print('off equal', np.array_equal(E['off'], off), 'gap equal', np.array_equal(E['gap'], gap),
      'G maxdiff', np.abs(E['score'] - G).max(), 'n', len(G))
print('weights1', dict(zip(F.N16, np.round(fit['weights1'], 3))))
print('head1 groups', fit['fit']['head1'])
np.savez('/home/user/work/SCORES_lsml_r0.npz', uids=f['uids'], off=off, original_index=c['original_index'],
         s1=s1, gap=gap, G=G, s1_rawsum=s1)
