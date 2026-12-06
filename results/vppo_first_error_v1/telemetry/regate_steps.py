"""B-self (Omri approved 2026-12-06 06:09 UTC): re-apply the extract gate at 2e-6 instead of 1e-6 (one float32 ulp at
16-32 nats; the only channel above 1e-6 is energy_level = logsumexp). Writes a NEW file <name>_gate2e-6.npz with every
array identical and info.gate.status re-evaluated; the original status, tolerance and approval are recorded.
python regate_steps.py IN.npz OUT.npz"""
import json, os, sys
import numpy as np
src, dst = sys.argv[1], sys.argv[2]; assert not os.path.exists(dst)
with np.load(src, allow_pickle=False) as z:
    arrs = {k: z[k] for k in z.files}
info = json.loads(str(arrs['info'])); g = info['gate']
assert g['answers'] > 0 and g['max_abs_diff_all'] <= 2e-6, g
g.update(original_status=g['status'], tolerance=2e-6, original_tolerance=1e-6,
         approved='Omri 2026-12-06 06:09 UTC (one float32 ulp; channel energy_level)', status='PASS')
arrs['info'] = np.array(json.dumps(info))
np.savez_compressed(dst, **arrs)
with np.load(dst, allow_pickle=False) as z:
    assert all(np.array_equal(z[k], arrs[k], equal_nan=arrs[k].dtype.kind == 'f') for k in arrs if k != 'info')
print('REGATE', os.path.basename(dst), g['max_abs_diff_all'], 'PASS at 2e-6')
