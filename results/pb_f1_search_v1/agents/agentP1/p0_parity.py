"""Parity gate of the brief (the only label read before FROZEN.md): score Rule C's flagsC and f0 on dev.
PB F1 of flagsC must be 43.6362; PRMBench PRMScore of flagsC 68.9099; PRMBench PRMScore of f0 68.3277."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L

t0 = time.time(); R = {}
B = load_dev('processbench', draws=10); Cd = B['Cd']
Z = np.load(f'{WS}/agentS2/out/RULES_processbench.npz'); assert (Z['uids'] == Cd.uids).all()
m = RA.score_flags(Cd, Z['flagsC'])
R['pb'] = dict(F1_flagsC=m['F1'], ok=bool(abs(m['F1'] - 43.6362) < 1e-3))
B = load_dev('prmbench', draws=10); Cd = B['Cd']
Z = np.load(f'{WS}/agentS2/out/RULES_prmbench.npz'); assert (Z['uids'] == Cd.uids).all()
mC = RA.score_flags(Cd, Z['flagsC']); m0 = RA.score_flags(Cd, B['f0'])
R['prmb'] = dict(PRMScore_flagsC=mC['PRMScore'], PRMScore_f0=m0['PRMScore'],
                 ok=bool(abs(mC['PRMScore'] - 68.9099) < 1e-3 and abs(m0['PRMScore'] - 68.3277) < 1e-3))
R['PASS'] = R['pb']['ok'] and R['prmb']['ok']; R['seconds'] = round(time.time() - t0, 1)
R['time'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
print(json.dumps(R, indent=1)); json.dump(R, open(f'{WS}/agentP1/out/PARITY.json', 'w'), indent=1)
