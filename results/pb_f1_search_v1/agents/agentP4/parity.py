"""Parity gate of the brief (reference flags only): Rule C flagsC -> PB F1 43.6362, PRMBench 68.9099; f0 -> PRMBench 68.3277.
Reads labels ONLY through RA.score_flags of these reference flags."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L
t0 = time.time(); R = {}
for bench, key, want_c, want_f0 in (('processbench', 'F1', 43.6362, None), ('prmbench', 'PRMScore', 68.9099, 68.3277)):
    B = load_dev(bench, draws=10); Cd = B['Cd']
    Z = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz'); assert (Z['uids'] == Cd.uids).all()
    mc = RA.score_flags(Cd, Z['flagsC']); m0 = RA.score_flags(Cd, B['f0'])
    d = dict(ruleC=mc[key], f0=m0[key], ok_C=bool(abs(mc[key] - want_c) < 1e-3))
    if want_f0 is not None: d['ok_f0'] = bool(abs(m0[key] - want_f0) < 1e-3)
    R[bench] = d
R['PASS'] = all(v.get('ok_C', True) and v.get('ok_f0', True) for v in R.values() if isinstance(v, dict))
R['seconds'] = time.time() - t0
print(json.dumps(R, indent=1)); json.dump(R, open(f'{WS}/agentP4/out/PARITY.json', 'w'), indent=1)
