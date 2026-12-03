"""Parity gate of the brief (agentP5). Reads labels ONLY through RA.score_flags of the two reference flag sets
(Rule C flagsC from agentS2, and f0). PB F1 43.6362, PRMBench 68.9099; PRMBench f0 68.3277."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L
t0 = time.time(); R = {}
for bench, key, ref in (('processbench', 'F1', 43.6362), ('prmbench', 'PRMScore', 68.9099)):
    B = load_dev(bench, draws=10); Cd = B['Cd']
    Z = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz'); assert (Z['uids'] == Cd.uids).all()
    m = RA.score_flags(Cd, Z['flagsC'])
    R[bench] = dict(ruleC=m[key], ok_ruleC=bool(abs(m[key] - ref) < 1e-3))
    if bench == 'prmbench':
        m0 = RA.score_flags(Cd, B['f0']); R[bench].update(f0=m0[key], ok_f0=bool(abs(m0[key] - 68.3277) < 1e-3))
    print(bench, R[bench], round(time.time() - t0, 1), 's', flush=True)
R['PASS'] = bool(R['processbench']['ok_ruleC'] and R['prmbench']['ok_ruleC'] and R['prmbench']['ok_f0'])
R['seconds'] = time.time() - t0
print(json.dumps(R, indent=1)); json.dump(R, open(f'{WS}/agentP5/out/PARITY.json', 'w'), indent=1)
