"""Independent re-scoring of every agent's frozen flags (dev only) against Rule C, through the harness metric directly
(not the agents' own evaluation scripts). Paired 95% group-bootstrap CIs, 2,000 draws, same seed as load_dev."""
import json, sys
from pathlib import Path

import numpy as np

WS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(WS / 'agentX1'))
from common import load_dev, RA, L  # noqa: E402

SRC = {
    'processbench': {
        'P1': ('agentP1/out/RULES_P1_processbench.npz', ['flags_V1_CPG', 'flags_V2_CPP', 'flags_V3_MIN']),
        'P2': ('agentP2/out/RULES_P2_processbench.npz', ['V1_SEL', 'V2_SDK', 'V3_SDG']),
        'P3': ('agentP3/out/RULES_P3_processbench.npz', ['V1', 'V2', 'V3']),
        'P4': ('agentP4/out/RULES_processbench.npz', ['flagsV1', 'flagsV2', 'flagsV3']),
        'P5': ('agentP5/out/FLAGS_processbench.npz', ['V1_regroup_parisi_sml', 'V2_parisi_sml', 'V3_c4u_levels_jumps']),
    },
}
SRC['prmbench'] = {k: (v[0].replace('processbench', 'prmbench'), v[1]) for k, v in SRC['processbench'].items()}

res = {}
for bench, key in (('processbench', 'F1'), ('prmbench', 'PRMScore')):
    B = load_dev(bench, draws=2000)
    Cd, bd, gid, f0 = B['Cd'], B['bd'], B['gid'], B['f0']
    ref_fl = np.load(WS / 'agentS2' / 'out' / f'RULES_{bench}.npz')['flagsC']
    mref = RA.score_flags(Cd, ref_fl, bd.W, gid)
    m0 = RA.score_flags(Cd, f0, bd.W, gid)
    rows = {}

    def row(name, fl):
        m = RA.score_flags(Cd, fl, bd.W, gid)
        zero = float(np.mean(np.add.reduceat(fl.astype(int), Cd.off[:-1]) == 0))
        r = dict(value=float(m[key]), vs_ruleC=RA.diff_ci(m, mref, key), vs_no_gate=RA.diff_ci(m, m0, key), zero_share=zero)
        if bench == 'processbench':
            r.update(err_acc=float(m['err_acc']), clean_acc=float(m['clean_acc']))
        return r

    rows['ruleC'] = row('ruleC', ref_fl)
    for agent, (path, keys) in SRC[bench].items():
        z = np.load(WS / path)
        assert (z['uids'] == Cd.uids).all(), (agent, bench)
        for k in keys:
            fl = z[k].astype(bool)
            assert fl.shape == ref_fl.shape, (agent, k)
            rows[f'{agent}:{k}'] = row(k, fl)
    res[bench] = rows
    print(f'\n== {bench} ({key}), Rule C {rows["ruleC"]["value"]:.4f}')
    for name, r in rows.items():
        d = r['vs_ruleC']
        extra = f" err {r['err_acc']:.2f} clean {r['clean_acc']:.2f}" if bench == 'processbench' else ''
        print(f"{name:28s} {r['value']:8.4f}  d {d['delta']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] zero {r['zero_share']:.3f}{extra}")
json.dump(res, open(OUT, 'w'), indent=1)
print('\nwritten', OUT)
