"""Replay results/ssl_position_recalibration_dev_v1_2026-12-01 in memory; save real-dev head scores per arm.
Writes only to the scratchpad. Mirrors run.py predict(), but keeps s1/s2 (real dev) instead of only final flags."""
import importlib.util, sys, json, numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
OUTDIR = Path(sys.argv[1])
RUN = Path('/Users/osegev/Desktop/hallucination_detection/results/ssl_position_recalibration_dev_v1_2026-12-01/run.py')
spec = importlib.util.spec_from_file_location('recal_run', RUN); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
Pos, Phase, A, L = R.Pos, R.Phase, R.A, R.L
source = Path('/private/tmp/rz-planning.MljJwP'); bundle = source / 'tok_v3v4'
manifest = R.hashed_manifest(bundle)
split = Pos.read_json(Pos.REPLAY / 'dev_inputs' / 'inputs' / 'SPLIT.json')
reference = Pos.read_json(source / 'frozen/token_level/TABLES.json')
saved = {}
with TemporaryDirectory(prefix='claude-replay-') as parent:
    temporary = Path(parent)
    token_module, transform = Pos.load_transforms(source / 'code.zip', temporary)
    for bench in Pos.SIZES:
        z = Phase.features(bench)
        sources = {}
        original = Pos.replay_baseline(bench, sources)
        c_path = source / 'tokens' / f'TOK_{bench}_C.npz'
        dev_arms, tables = Pos.fit_corrections(bench, original, c_path, temporary, token_module, transform, reference)
        known, archive, repaired, corrected, child = R.synthetic(bench, z, split, source, bundle, manifest, temporary, token_module, tables['token_position'])
        legacy = R.history_parity(bench, z, known, archive, original)
        fold, _ = Phase.partition(z, bench)
        by_uid = dict(zip(z['uids'], fold))
        pair_fold = np.array([by_uid[u] for u in known['parent'][:known['n_pairs']]])
        cal_ids = np.flatnonzero(pair_fold == 'calibration')
        cal = Phase.slice_pairs(known, cal_ids)
        pp = SimpleNamespace(off=known['off'], pos=np.arange(known['off'][-1]) - np.repeat(known['off'][:-1], np.diff(known['off'])))
        prefix_arms = dict(original_recalibrated=repaired, step_position=repaired, step_and_token_position=corrected)
        out = dict(uids=z['uids'], off=z['off'], fold=fold, syncal_s1=z['score1'], syncal_s2=z['score2'],
                   syncal_gap=z['flags_gap'], syncal_final=z['flags_final'], syncal_tau=np.array(legacy['tau']))
        for arm in R.ARMS[1:]:
            rr = dev_arms.get(arm, z['raw']); pr = prefix_arms[arm]
            if arm in dev_arms:
                tab = tables['step_position'][arm]
                rr = R.center(rr, original.pool, tab, transform); pr = R.center(pr, pp, tab, transform)
            rg = L.RankGauss(rr, z['act']); x1 = L.r0_cols(rr, z['act'], z['off'])
            (s1, s2), (w1, w2), fits = Phase.fit_maps(x1, rg(rr, z['act']), 'lsml')
            pgap = L.gap_flags(L.r0_cols(pr, known['act'], known['off']) @ w1, known['off'])
            ps2 = rg(pr, known['act']) @ w2
            gap = L.gap_flags(s1, z['off'])
            selected, rows = cal
            taus = {'evaluation': A.calibrate(bench, pgap[rows], ps2[rows], selected)['tau'], 'full_dev': A.calibrate(bench, pgap, ps2, known)['tau']}
            # parity with the sealed predictions
            sealed = np.load(RUN.parent / f'{bench}_PREDICTIONS.npz', allow_pickle=False)
            for panel, t in taus.items():
                assert np.array_equal(gap & (s2 > t), sealed[f'{arm}_{panel}']), (bench, arm, panel)
            out.update({f'{arm}_s1': s1, f'{arm}_s2': s2, f'{arm}_gap': gap, f'{arm}_tau_eval': np.array(taus['evaluation']), f'{arm}_tau_full': np.array(taus['full_dev'])})
            print(bench, arm, 'parity OK', {k: round(float(v), 4) for k, v in taus.items()}, flush=True)
        np.savez_compressed(OUTDIR / f'{bench}_arm_scores.npz', **out)
print('done')
