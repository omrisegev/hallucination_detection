"""How did archived SynCal fill realized_z (col 11) on synthetic prefixes, vs the 'repaired' within-prefix rebuild?"""
import importlib.util, numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
spec = importlib.util.spec_from_file_location('r', '/Users/osegev/Desktop/hallucination_detection/results/ssl_position_recalibration_dev_v1_2026-12-01/run.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
Pos, Phase, A = R.Pos, R.Phase, R.A
source = Path('/private/tmp/rz-planning.MljJwP'); bundle = source / 'tok_v3v4'
manifest = R.hashed_manifest(bundle); split = Pos.read_json(Pos.REPLAY / 'dev_inputs' / 'inputs' / 'SPLIT.json')
reference = Pos.read_json(source / 'frozen/token_level/TABLES.json')
with TemporaryDirectory() as t:
    t = Path(t); tm, tr = Pos.load_transforms(source / 'code.zip', t)
    bench = 'processbench'
    z = Phase.features(bench); original = Pos.replay_baseline(bench, {})
    dev_arms, tables = Pos.fit_corrections(bench, original, source / 'tokens' / f'TOK_{bench}_C.npz', t, tm, tr, reference)
    known, archive, repaired, corrected, child = R.synthetic(bench, z, split, source, bundle, manifest, t, tm, tables['token_position'])
    off = known['off']; npair = known['n_pairs']
    a11, r11 = known['raw'][:, 11], repaired[:, 11]
    # compare clean prefix last step (the step that may be flagged) and corrupted prefix last step
    last = off[1:] - 1
    print('pairs', npair, 'prefix rows', len(off) - 1)
    for name, idx in (('clean prefixes', np.arange(npair)), ('corrupted prefixes', np.arange(npair, 2 * npair))):
        la, lr = a11[last[idx]], r11[last[idx]]
        print(f'{name:20s} last-step realized_z  archived mean={la.mean():+.3f} sd={la.std():.3f} | rebuilt-within-prefix mean={lr.mean():+.3f} sd={lr.std():.3f} | corr={np.corrcoef(la, lr)[0,1]:.3f}')
    # Is archived clean-prefix col11 equal to the full-answer realized_z (sliced)?
    full = z['raw'][:, 11]
    parents = known['parent'][:npair]; uid_index = {u: i for i, u in enumerate(z['uids'])}
    eq = []
    for j in range(npair):
        i = uid_index[parents[j]]; a, b = off[j], off[j + 1]
        eq.append(np.allclose(a11[a:b], full[z['off'][i]:z['off'][i] + (b - a)], atol=1e-6))
    print('archived clean-prefix realized_z == full-answer realized_z sliced to the prefix:', int(np.sum(eq)), '/', npair)
