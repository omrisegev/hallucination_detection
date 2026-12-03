"""Parity gate of the brief (2026-11-22). LABEL-USING only for the reference flags (Rule C flagsC and f0).
PB: flagsC -> F1 43.6362; PRMBench: flagsC -> 68.9099, f0 -> 68.3277."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L
t0 = time.time(); R = {}
for bench, key in (('processbench', 'F1'), ('prmbench', 'PRMScore')):
    B = load_dev(bench, draws=10); Cd = B['Cd']
    Z = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz'); assert (Z['uids'] == Cd.uids).all()
    mC = RA.score_flags(Cd, Z['flagsC']); m0 = RA.score_flags(Cd, B['f0'])
    R[bench] = dict(flagsC=mC[key], f0=m0[key])
R['ok_pb'] = bool(abs(R['processbench']['flagsC'] - 43.6362) < 1e-3)
R['ok_prmb_C'] = bool(abs(R['prmbench']['flagsC'] - 68.9099) < 1e-3)
R['ok_prmb_f0'] = bool(abs(R['prmbench']['f0'] - 68.3277) < 1e-3)
R['PASS'] = R['ok_pb'] and R['ok_prmb_C'] and R['ok_prmb_f0']; R['seconds'] = round(time.time() - t0, 1)
print(json.dumps(R, indent=1)); json.dump(R, open(f'{WS}/agentP3/out/PARITY.json', 'w'), indent=1)
