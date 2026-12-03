"""agentP2 parity gate (brief): Rule C flags (agentS2/out/RULES_<bench>.npz, key flagsC) must give PB F1 43.6362 and
PRMBench PRMScore 68.9099; f0 (no gate) must give PRMBench 68.3277. Reference flags only (no agentP2 rule is scored)."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L

t0 = time.time(); R = {}
for bench, key, target in (('processbench', 'F1', 43.6362), ('prmbench', 'PRMScore', 68.9099)):
    B = load_dev(bench, draws=10); Cd = B['Cd']
    Z = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz'); assert (Z['uids'] == Cd.uids).all()
    m = RA.score_flags(Cd, Z['flagsC'])
    R[bench] = dict(ruleC=m[key], ruleC_ok=bool(abs(m[key] - target) < 1e-3))
    if bench == 'prmbench':
        m0 = RA.score_flags(Cd, B['f0']); R[bench].update(no_gate=m0[key], no_gate_ok=bool(abs(m0[key] - 68.3277) < 1e-3))
    else:
        R[bench].update(err_acc=m['err_acc'], clean_acc=m['clean_acc'])
R['PASS'] = bool(R['processbench']['ruleC_ok'] and R['prmbench']['ruleC_ok'] and R['prmbench']['no_gate_ok'])
R['seconds'] = time.time() - t0
print(json.dumps(R, indent=1)); json.dump(R, open(f'{WS}/agentP2/out/PARITY.json', 'w'), indent=1)
