"""Replay frozen SynCal-corrected-simple-v1 G on ProcessBench dev (no labels) and check the freeze hashes.
Usage: python export_syncal_g.py <dir holding syncal_simple_frozen_v1_2026-12-03, syncal_cgcp_frozen_v1_2026-12-03,
       ssl_feature_diagnostics_v1_2026-11-26/inputs> <out.npz>"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); OUT = sys.argv[2]
sys.path.insert(0, str(R / 'syncal_simple_frozen_v1_2026-12-03'))
import simple as S
F = S.F
S.check_cgcp()

def array_sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a); h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()

bench = 'processbench'
split = json.loads((R / 'ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/SPLIT.json').read_text())[bench]
with np.load(R / 'ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_processbench_C.npz', allow_pickle=False) as s:
    uids, offsets, nonempty = s['uids'].astype(str), s['offsets'], s['nonempty']
    stats, step5, act = s['stats'], s['step5'], s['digit_active']
answers = np.array([split[u][1] == 'dev' for u in uids])
p = F.pool(bench, offsets, nonempty, stats, step5, act, answers)
out = S.apply(p, S.load_params(bench))
fz = json.loads((R / 'syncal_simple_frozen_v1_2026-12-03/FROZEN_SIMPLE.json').read_text())['benchmarks'][bench]
dev = fz['sides']['dev']
chk = dict(score=array_sha(np.round(out['score'], 9)) == dev['score_sha256_1e9'],
           flags=array_sha(out['flags']) == dev['flags_sha256'], pred=array_sha(out['prediction']) == dev['prediction_sha256'],
           uids=array_sha(uids[answers].astype('U')) == dev['uids_sha256'], opened=int((out['prediction'] >= 0).sum()) == dev['opened'],
           tau=fz['tau'] == S.TAU[bench])
print(chk); assert all(chk.values())
np.savez_compressed(OUT, uids=uids[answers], off=p['off'], G=out['score'], flags=out['flags'], prediction=out['prediction'],
                    original_index=p['original_index'], tau=S.TAU[bench])
print('n answers', len(p['off']) - 1, 'steps', p['off'][-1], 'tau', S.TAU[bench])
