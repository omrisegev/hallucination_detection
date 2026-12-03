"""Dev-only checks of SynCal-corrected-simple-v1, requested by Omri on 2026-12-03 before making it the primary candidate.

1. Reconcile with Step 534: there the corrected global score with a synthetic threshold gave only +0.13 on PB dev and
   opened 74.7% of answers. Separate the readout (GAP & G > tau vs first crossing over all steps) from the threshold.
2. Placebos: rerun the whole simple rule (refit RankGauss + L-SML on dev, recalibrate tau on the synthetic pairs) with
   the trio columns replaced by noise, with a zero position table, and with no correction at all (SynCal's head 2).
Reads dev labels only (already read many times). Never reads test labels. Development evidence, not confirmation.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/Users/osegev/Desktop/hallucination_detection')
FZ = ROOT / 'results/syncal_cgcp_frozen_v1_2026-12-03'
sys.path.insert(0, str(FZ))
import recipe as F


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


P1 = load('phase1', ROOT / 'results/ssl_synthetic_readout_dev_v1_2026-11-27/phase1.py')
S2 = load('s2', ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01/stage2.py')
M = load('step534_run', ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01/run.py')
LL, RA, Pos = S2.L, S2.RA, S2.Pos
BETAS = np.round(np.arange(0, 1.0001, .01), 2)
FROZEN_TAU = {'processbench': 1.5396525250429214, 'prmbench': 1.856337043532685}
STEP534_RECAL_TAU = json.loads((ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01/FREEZE.json').read_text())
TRIO_J = list(F.TRIO.values())
NOISE_SEEDS = range(5)


def pseudo_metric(bench, flags, off, kerr, sub):
    if bench == 'processbench':
        return P1.L.pb_metrics(P1.L.pb_predict(flags, off), kerr, sub)['average F1']
    err = np.zeros(off[-1], bool); w = kerr >= 0; err[off[:-1][w] + kerr[w]] = True
    return P1.L.prmscore(err, flags, np.ones(off[-1], bool), off)


def calibrate(bench, ssyn, gap_syn, offp, meta, use_gap):
    """SynCal's beta rule: tau = (1-beta) quantile of pseudo-clean reference steps; max pseudo-metric, ties -> larger beta."""
    clean = np.zeros(len(ssyn), bool); clean[:offp[meta['n_pairs']]] = True
    ref = ssyn[clean & gap_syn] if use_gap else ssyn[clean]
    curve = []
    for b in BETAS:
        t = -np.inf if b >= 1 else (ref.max() if b <= 0 else np.quantile(ref, 1 - b))
        f = ssyn > t
        curve.append(pseudo_metric(bench, f & gap_syn if use_gap else f, offp, meta['kerr'], meta['sub']))
    curve = np.array(curve); best = BETAS[np.flatnonzero(curve >= curve.max() - 1e-12)].max()
    tau = -np.inf if best >= 1 else (ref.max() if best <= 0 else float(np.quantile(ref, 1 - best)))
    return float(tau), dict(beta=float(best), tau=float(tau), pseudo_max=round(float(curve.max()), 2))


out = {}
for bench in F.BENCHES:
    prm = F.load_params(FZ / f'PARAMS_{bench}.npz')
    split = json.loads(S2.G.FULL_SPLIT.read_text())[bench]
    with np.load(ROOT / f'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_{bench}_C.npz') as s:
        dev = np.array([split[u][1] == 'dev' for u in s['uids'].astype(str)])
        p = F.pool(bench, s['offsets'], s['nonempty'], s['stats'], s['step5'], s['digit_active'], dev)
    off, act = p['off'], p['act']
    raw = F.readout(p)
    o = F.apply(p, prm)
    gap_real = o['gap']
    z = P1.features(bench); c = P1.pool_original(bench, z)
    pc, pw, meta, _ = P1.pair_pools(bench, c, z)
    rp = np.vstack([P1.readout(pc, 'top10', prefix=True), P1.readout(pw, 'top10', prefix=True)])
    ap = np.vstack([pc.act, pw.act]).astype(bool); offp = meta['off']
    gap_syn = F.gap_flags(F.r0_cols(rp, ap, offp) @ prm['weights1'], offp)
    data = S2.labels(bench, 'dev'); assert np.array_equal(data.off, off)
    boot = Pos.Boot(data.group, draws=2000, seed=20261118)
    metric = 'F1' if bench == 'processbench' else 'PRMScore'
    pb = bench == 'processbench'

    # ---- score variants: (real dev score, synthetic-pair score)
    def frozen_g(x, a, of):
        return F.rankgauss(F.center_trio(x, of, prm['table']), a, prm['refs_corrected']) @ prm['weights_corrected']

    variants = {'real table (frozen G)': (frozen_g(raw, act, off), frozen_g(rp, ap, offp)),
                'no correction (SynCal head 2)': (F.rankgauss(raw, act, prm['refs_original']) @ prm['weights2'],
                                                  F.rankgauss(rp, ap, prm['refs_original']) @ prm['weights2'])}

    def refit(transform, name):
        mx, my = transform(raw, off, 'real'), transform(rp, offp, 'syn')
        fit = M.fit_maps(mx, act, off, 'lsml')
        variants[name] = (fit.s2, fit.rg(my, ap) @ fit.w2)
        return np.asarray(fit.w2)

    weights = {}
    weights['real table refit (check)'] = refit(lambda x, of, side: F.center_trio(x, of, prm['table']), 'real table refit (check)')
    zero = {n: {k: 0. for k in range(F.CAP + 1)} for n in F.TRIO}
    weights['zero table'] = refit(lambda x, of, side: F.center_trio(x, of, zero), 'zero table')
    for sd in NOISE_SEEDS:
        def noise(x, of, side, sd=sd):
            y = x.copy(); rng = np.random.default_rng(1000 * sd + (0 if side == 'real' else 1))
            y[:, TRIO_J] = rng.standard_normal((len(x), len(TRIO_J))); return y
        weights[f'trio = noise, seed {sd}'] = refit(noise, f'trio = noise, seed {sd}')
    weights['real table (frozen G)'] = prm['weights_corrected']; weights['no correction (SynCal head 2)'] = prm['weights2']

    arms, info = {'SynCal': o['syncal_frozen'], 'CGCP': o['corrected_global_change_point']}, {}
    for name, (sc, ssyn) in variants.items():
        tau, inf = calibrate(bench, ssyn, gap_syn, offp, meta, use_gap=not pb)
        arms[f'simple rule | {name}'] = (sc > tau) if pb else (gap_real & (sc > tau))
        info[f'simple rule | {name}'] = inf
    if pb:   # reconciliation with Step 534, real G
        sc, ssyn = variants['real table (frozen G)']
        tau_g, inf = calibrate(bench, ssyn, gap_syn, offp, meta, use_gap=True)
        arms['GAP & G > tau (tau recalibrated for GAP)'] = gap_real & (sc > tau_g); info['GAP & G > tau (tau recalibrated for GAP)'] = inf
        arms['GAP & G > simple tau 1.5397'] = gap_real & (sc > FROZEN_TAU[bench])
        t534 = STEP534_RECAL_TAU['benchmarks'][bench]['recalibration']['tau']
        arms[f'GAP & G > Step 534 tau {t534:.4f} (its recalibrated arm)'] = gap_real & (sc > t534)
        arms[f'first crossing G > Step 534 tau {t534:.4f}'] = sc > t534
        info['Step 534 recalibration'] = STEP534_RECAL_TAU['benchmarks'][bench]['recalibration']
    res, sc_ = {}, {}
    ref_name = 'simple rule | real table (frozen G)'
    for name, flags in arms.items():
        sc_[name] = RA.score_flags(data, flags, boot.W, boot.gi, LL.pb_predict(flags, off))['_boot'][metric]
    for name, flags in arms.items():
        r = dict(value=round(float(sc_[name][0]), 2), units=F.units(bench, flags, off))
        if pb:
            r['open_share'] = round(100 * r['units'] / (len(off) - 1), 1)
        for base, key in (('SynCal', 'vs_syncal'), (ref_name, 'vs_simple')):
            if name != base:
                d = sc_[name] - sc_[base]
                r[key] = dict(delta=round(float(d[0]), 2), ci=[round(x, 2) for x in LL.ci(d)],
                              share_le0=round(float(np.mean(d[1:] <= 0)), 4))
        res[name] = r
    tw = {n: dict(trio=[round(float(w[j]), 3) for j in TRIO_J], dominant_freq16=round(float(w[9]), 3),
                  digits=round(float(np.sum(w[13:])), 3)) for n, w in weights.items()}
    out[bench] = dict(n_answers=len(off) - 1, calibration=info, arms=res, head2_weights=tw)
    print('==', bench)
    for n, r in res.items():
        print(f'  {n:58s} {r["value"]:6.2f} units {r["units"]:5d}', r.get('vs_syncal', ''), '| vs simple', r.get('vs_simple', ''))
    for n, r in info.items():
        print('   cal', n, r)
    for n, r in tw.items():
        print('   w', n, r)
(Path(__file__).parent / 'CHECKS_DEV.json').write_text(json.dumps(out, indent=1))
