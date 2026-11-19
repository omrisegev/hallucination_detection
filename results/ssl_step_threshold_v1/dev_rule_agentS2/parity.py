"""Parity gate (brief): PB true-pi sC gate F1 41.653 / SLA 30.304; PRMBench no gate 68.3277, gate .8648 by sC 67.7636."""
import sys, json, numpy as np
WS='/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L
R = {}
B = load_dev('processbench', draws=10); Cd=B['Cd']
op = RA.gate_open(B['sC'], .646); m = RA.score_flags(Cd, B['f0'] & L.expand(op, Cd.off))
R['pb'] = dict(F1=m['F1'], SLA=m['SLA'], ok=bool(abs(m['F1']-41.653)<1e-3 and abs(m['SLA']-30.304)<1e-3))
B = load_dev('prmbench', draws=10); Cd=B['Cd']
m0 = RA.score_flags(Cd, B['f0']); op = RA.gate_open(B['sC'], .8648); m1 = RA.score_flags(Cd, B['f0'] & L.expand(op, Cd.off))
R['prmb'] = dict(no_gate=m0['PRMScore'], gate8648=m1['PRMScore'], ok=bool(abs(m0['PRMScore']-68.3277)<1e-3 and abs(m1['PRMScore']-67.7636)<1e-3))
R['PASS'] = R['pb']['ok'] and R['prmb']['ok']
print(json.dumps(R, indent=1)); json.dump(R, open('out/PARITY.json','w'), indent=1)
