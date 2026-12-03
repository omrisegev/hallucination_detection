"""Parity check of the dev-only workspace pbf1_ws against the frozen Rule C dev numbers (agentS2/out/EVAL.json).

Run with cwd = the workspace and HD_ROOT=<ws>/hd. Point estimates only (row 0 of the bootstrap)."""
import json, sys
from pathlib import Path

import numpy as np

WS = Path(sys.argv[1])
sys.path.insert(0, str(WS / 'agentX1'))
from common import load_dev, RA, L  # noqa: E402

EV = json.load(open(WS / 'agentS2' / 'out' / 'EVAL.json'))
ok = True
for bench, key, pi in (('processbench', 'F1', .646), ('prmbench', 'PRMScore', .8648)):
    B = load_dev(bench, draws=20)
    Cd, f0, sC = B['Cd'], B['f0'], B['sC']
    Z = np.load(WS / 'agentS2' / 'out' / f'RULES_{bench}.npz')
    assert (Z['uids'] == Cd.uids).all()
    assert set(Cd.side) == {'dev'}
    arms = {'C': Z['flagsC'], 'no_gate': f0}
    for arm, fl in arms.items():
        m = RA.score_flags(Cd, fl)
        want = EV[bench]['arms'][arm][key]
        got = float(m[key])
        good = abs(got - want) < 1e-3
        ok &= good
        extra = ''
        if bench == 'processbench':
            extra = f" err {m['err_acc']:.4f} (want {EV[bench]['arms'][arm]['err_acc']}) clean {m['clean_acc']:.4f} " \
                    f"(want {EV[bench]['arms'][arm]['clean_acc']})"
            good2 = abs(m['err_acc'] - EV[bench]['arms'][arm]['err_acc']) < 1e-3 and \
                abs(m['clean_acc'] - EV[bench]['arms'][arm]['clean_acc']) < 1e-3
            ok &= good2
        print(f'{bench:12s} {arm:8s} {key} {got:.4f} want {want:.4f} {"OK" if good else "MISMATCH"}{extra}')
    # parity gate of the 2026-11-19 brief (true-pi answer gate by sC; labels of the dev side only)
    op = RA.gate_open(sC, pi)
    m = RA.score_flags(Cd, f0 & L.expand(op, Cd.off))
    want = 41.653043652342205 if bench == 'processbench' else 67.76360245904168
    good = abs(float(m[key]) - want) < 1e-3
    ok &= good
    print(f'{bench:12s} gate@{pi} {key} {float(m[key]):.4f} want {want:.4f} {"OK" if good else "MISMATCH"}')
    print(f'{bench:12s} dev answers {Cd.n if hasattr(Cd, "n") else len(Cd.uids)}, steps {Cd.off[-1]}')

# masking check: no test-side label survives in the workspace label files
split = json.load(open(WS / 'W' / 'inputs' / 'SPLIT.json'))
gold = json.load(open(WS / 'W' / 'processbench_gold.json'))
lab = json.load(open(WS / 'W' / 'inputs' / 'prmbench_C_labels.json'))
pb_left = sum(1 for g in gold if split['processbench'][g['uid']][1] != 'dev' and g['label'] != -1)
pr_left = sum(1 for r in lab if split['prmbench'][r['idx']][1] != 'dev' and (r['error_steps'] or r['classification'] != 'masked'))
print(f'test-side labels left: PB {pb_left}, PRMBench {pr_left}')
ok &= pb_left == 0 and pr_left == 0
print('PARITY', 'PASS' if ok else 'FAIL')
