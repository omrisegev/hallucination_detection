"""Descriptive: fit RankGauss + L-SML on ALL answers of a benchmark (no labels), score on all answers.
Compares with the frozen dev-fitted parameters applied to the same full population."""
import importlib.util, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path('/Users/osegev/Desktop/hallucination_detection')
FZ = ROOT / 'results/syncal_cgcp_frozen_v1_2026-12-03'
S534 = ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01'
sys.path.insert(0, str(FZ))
import recipe as F


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


S2 = load('s2', S534 / 'stage2.py')
G, L, D, RA, Pos = S2.G, S2.L, S2.D, S2.RA, S2.Pos
M = G  # run.py exposes Phase / L


def labels_all(bench):
    split = json.loads(G.FULL_SPLIT.read_text())
    gold = {r['uid']: r for r in json.loads(S2.GOLD.read_text())} if bench == 'processbench' else None
    rows = json.loads(S2.PRMB_LABELS.read_text()) if bench == 'prmbench' else None
    part = D.load_pool(S2.INPUT, bench, 'C', split, gold, rows)
    if bench == 'processbench':
        lab, err, keep, sub = part.lab, part.wrong_step, np.ones(part.off[-1], bool), part.sub
    else:
        err, keep, sub = part.err, part.keep, np.full(part.n, '')
        lab = np.array([int(np.flatnonzero(err[a:b])[0]) if err[a:b].any() else -1
                        for a, b in zip(part.off[:-1], part.off[1:])], dtype=np.int64)
    return SimpleNamespace(bench=bench, n=part.n, uids=part.uids, off=part.off, lab=lab, sub=sub,
                           err=err.astype(bool), keep=keep.astype(bool), group=part.group)


def fit(raw, act, off):
    rg = M.L.RankGauss(raw, act)
    (s1, s2), (w1, w2), (m1, m2) = M.Phase.fit_maps(M.L.r0_cols(raw, act, off), rg(raw, act), 'lsml')
    return s1, s2, w1, w2, m2


def arms(bench, raw, act, off, s1, s2, tau, s2c):
    gap = F.gap_flags(s1, off)
    syncal = gap & (s2 > tau)
    k = F.units(bench, syncal, off)
    tau_c, cg, _ = F.transfer(bench, gap, s2c, k, off)
    return dict(syncal=syncal, syncal_cp=F.change_point_flags(syncal, s2, tau, off),
                corrected=cg, candidate=F.change_point_flags(cg, s2c, tau_c, off)), k


out = {}
for bench in F.BENCHES:
    with np.load(ROOT / f'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_{bench}_C.npz') as s:
        uids = s['uids'].astype(str)
        p = F.pool(bench, s['offsets'], s['nonempty'], s['stats'], s['step5'], s['digit_active'])
    data = labels_all(bench)
    order = {u: i for i, u in enumerate(data.uids.astype(str))}
    assert np.array_equal(uids, data.uids.astype(str)) and np.array_equal(p['off'], data.off), 'order mismatch'
    off, act = p['off'], p['act']
    raw = F.readout(p)
    params = F.load_params(FZ / f'PARAMS_{bench}.npz')
    tau = params['tau']

    # A: frozen dev-fitted parameters on all answers
    o = F.apply(p, params)
    A = dict(syncal=o['syncal_frozen'], syncal_cp=F.change_point_flags(o['syncal_frozen'], o['score_original'], tau, off),
             corrected=o['corrected_global'], candidate=o['corrected_global_change_point'])

    # sanity: fitting on dev reproduces SynCal's frozen head weights
    split = json.loads(G.FULL_SPLIT.read_text())[bench]
    dev = np.array([split[u][1] == 'dev' for u in uids])
    pd = F.pool(bench, *[None] * 0, **{}) if False else None
    with np.load(ROOT / f'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_{bench}_C.npz') as s:
        pdv = F.pool(bench, s['offsets'], s['nonempty'], s['stats'], s['step5'], s['digit_active'], dev)
    _, _, w1d, w2d, _ = fit(F.readout(pdv), pdv['act'], pdv['off'])
    sanity = float(max(np.abs(w1d - params['weights1']).max(), np.abs(w2d - params['weights2']).max()))

    # B: everything fitted on all answers (no labels); tau stays SynCal's synthetic-calibration value
    s1, s2, w1, w2, _ = fit(raw, act, off)
    table = F.position_table(raw, off)
    corr = F.center_trio(raw, off, table)
    _, s2c, _, w2c, m2c = fit(corr, act, off)
    B, kB = arms(bench, raw, act, off, s1, s2, tau, s2c)

    boot = Pos.Boot(data.group, draws=2000, seed=20261118)
    metric = 'F1' if bench == 'processbench' else 'PRMScore'
    res = {'n_answers': int(data.n), 'dev_fit_reproduces_syncal_weights_maxdiff': sanity}
    scores = {}
    for tag, arms_ in (('devfit', A), ('fullfit', B)):
        for name, flags in arms_.items():
            pred = L.pb_predict(flags, off)
            sc = RA.score_flags(data, flags, boot.W, boot.gi, pred)
            scores[f'{tag}:{name}'] = sc
            r = {metric: round(float(sc['_boot'][metric][0]), 2), 'ci': [round(x, 2) for x in L.ci(sc['_boot'][metric])],
                 'units': F.units(bench, flags, off)}
            res[f'{tag}:{name}'] = r
    for a, b in (('fullfit:candidate', 'fullfit:syncal'), ('devfit:candidate', 'devfit:syncal'),
                 ('fullfit:candidate', 'devfit:candidate'), ('fullfit:syncal', 'devfit:syncal'),
                 ('fullfit:candidate', 'fullfit:syncal_cp')):
        d = scores[a]['_boot'][metric] - scores[b]['_boot'][metric]
        res[f'{a} - {b}'] = dict(delta=round(float(d[0]), 2), ci=[round(x, 2) for x in L.ci(d)],
                                 share_le0=round(float(np.mean(d[1:] <= 0)), 4))
    out[bench] = res
    print(bench, json.dumps(res, indent=1))
(Path(__file__).parent / 'fullfit.json').write_text(json.dumps(out, indent=1))
