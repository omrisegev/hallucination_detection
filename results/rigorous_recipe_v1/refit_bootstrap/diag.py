"""Post-run diagnostic of the refit bootstrap (written AFTER seeing run.log; changes no decision).
1. Collapse draws: share of draws whose PRMScore falls > 2 points below the full-data value, per arm.
2. Their link to label-free events: a C4 sign different from the full-data sign, and the partition (ARI < 1).
3. Sensitivity of the decision contrasts: refit CIs over the draws whose C4 signs all equal the full-data signs.
python diag.py -> DIAG.json, diag.log (stdout)"""
import glob
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent
d = os.environ.get('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
NAMES = ['z(PRM)', 'PRM p'] + [str(n)[4:] for n in np.load(Path(d) / 'auto_raw_plus_z_bundle/inputs/INPUTS_qwen_prm_7b.npz')['names34'][18:34]]
CON = [('C4.Us', 'C10.EQ'), ('C4.U', 'C4.Us'), ('C4.U', 'C10.EQ'), ('C4.Us', 'C4.EQ')]
out = {}
for f in sorted(glob.glob(str(HERE / 'cells/*.npz'))):
    z = np.load(f); arms = list(z['arms']); P = z['prm']; s4 = z['c4_sign']; g = z['g']
    key = Path(f).stem.replace('__', '|')
    coll = {a: (P[1:, j] < P[0, j] - 2) for j, a in enumerate(arms)}
    stable = (s4[1:] == s4[0]).all(1)
    same_part = np.array([adjusted_rand_score(g[0], gb) for gb in g[1:]]) > 1 - 1e-12
    o = out[key] = dict(collapse_share={a: float(c.mean()) for a, c in coll.items()},
                        c4_signs_stable_share=float(stable.mean()), partition_same_share=float(same_part.mean()),
                        unstable_columns={}, stable_draw_ci={})
    print(f'{key}: C4 signs stable in {stable.mean():.3f} of draws, partition same in {same_part.mean():.3f}')
    print('   collapse share ' + ' '.join(f'{a} {c.mean():.3f}' for a, c in coll.items()))
    ce = coll['C4.EQ']
    for col in np.flatnonzero((s4[1:] != s4[0]).mean(0) > .02):
        dif = s4[1:, col] != s4[0, col]
        o['unstable_columns'][NAMES[col]] = dict(col=int(col), sign_differs_share=float(dif.mean()),
                                                 collapse_if_differs=float(ce[dif].mean()), collapse_if_same=float(ce[~dif].mean()))
        print(f'   col {col} {NAMES[col]}: C4 sign differs in {dif.mean():.3f}; C4 collapse share if it differs {ce[dif].mean():.3f}, if same {ce[~dif].mean():.3f}')
    if (~same_part).any():
        print(f'   C4 collapse share if partition differs {ce[~same_part].mean():.3f}, if same {ce[same_part].mean():.3f}')
        o['collapse_if_partition_differs'] = float(ce[~same_part].mean()); o['collapse_if_partition_same'] = float(ce[same_part].mean())
    line = '   stable-sign draws:'
    for a, b in CON:
        dd = P[1:, arms.index(a)] - P[1:, arms.index(b)]
        ci = [float(x) for x in np.quantile(dd[stable], [.025, .975])]
        o['stable_draw_ci'][f'{a} - {b}'] = dict(point=float(P[0, arms.index(a)] - P[0, arms.index(b)]), ci=ci, n=int(stable.sum()))
        line += f' {a}-{b} [{ci[0]:+.2f},{ci[1]:+.2f}]{"*" if ci[1] < 0 or ci[0] > 0 else ""}'
    print(line)
(HERE / 'DIAG.json').write_text(json.dumps(out, indent=1))
