"""Dev-only, descriptive: 'one score, one threshold' rules, threshold calibrated on the synthetic prefix pairs.

Score variants (all built from the frozen dev-fitted parameters of SynCal-corrected-global-cp-v1):
  G  = corrected global score (head 2)
  GW = z_dev(G) + answer_z(G): the same score, normalised against the dataset and within its own answer
  H  = z_dev(head-1 score) + z_dev(G): sum of the two heads
Rule: flag every step with score > tau. ProcessBench prediction = first flagged step.
tau: (a) synthetic: (1-beta) quantile of pseudo-clean step scores, beta in 0..1 by .01, max pseudo-metric (ties -> larger
beta), exactly as SynCal chose its tau; (b) count: same opened answers / flagged steps as SynCal (borrowed, reference).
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
LL, RA, Pos = S2.L, S2.RA, S2.Pos
BETAS = np.round(np.arange(0, 1.0001, .01), 2)


def scores(raw, act, off, prm, stats):
    s1 = F.r0_cols(raw, act, off) @ prm['weights1']
    corr = F.center_trio(raw, off, prm['table'])
    g = F.rankgauss(corr, act, prm['refs_corrected']) @ prm['weights_corrected']
    if stats is None:
        stats = dict(m1=s1.mean(), s1=s1.std(), mg=g.mean(), sg=g.std())
    zg = (g - stats['mg']) / stats['sg']
    return dict(G=g, GW=zg + F.answer_z(g, off), H=(s1 - stats['m1']) / stats['s1'] + zg), stats


def pseudo_metric(bench, flags, off, kerr, sub):
    if bench == 'processbench':
        return P1.L.pb_metrics(P1.L.pb_predict(flags, off), kerr, sub)['average F1']
    err = np.zeros(off[-1], bool); w = kerr >= 0; err[off[:-1][w] + kerr[w]] = True
    return P1.L.prmscore(err, flags, np.ones(off[-1], bool), off)


out = {}
for bench in ('prmbench',):
    prm = F.load_params(FZ / f'PARAMS_{bench}.npz')
    # real dev pool
    split = json.loads(S2.G.FULL_SPLIT.read_text())[bench]
    with np.load(ROOT / f'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_{bench}_C.npz') as s:
        dev = np.array([split[u][1] == 'dev' for u in s['uids'].astype(str)])
        p = F.pool(bench, s['offsets'], s['nonempty'], s['stats'], s['step5'], s['digit_active'], dev)
    off, act = p['off'], p['act']
    raw = F.readout(p)
    real, stats = scores(raw, act, off, prm, None)
    o = F.apply(p, prm); k = o['k']
    # synthetic prefix pairs (no labels)
    z = P1.features(bench); c = P1.pool_original(bench, z)
    pc, pw, meta, _ = P1.pair_pools(bench, c, z)
    rp = np.vstack([P1.readout(pc, 'top10', prefix=True), P1.readout(pw, 'top10', prefix=True)])
    ap = np.vstack([pc.act, pw.act]).astype(bool); offp = meta['off']; n = meta['n_pairs']
    syn, _ = scores(rp, ap, offp, prm, stats)
    clean_rows = np.arange(offp[n])
    data = S2.labels(bench, 'dev'); assert np.array_equal(data.off, off)
    boot = Pos.Boot(data.group, draws=2000, seed=20261118)
    metric = 'F1' if bench == 'processbench' else 'PRMScore'
    arms = {'SynCal': o['syncal_frozen'], 'candidate': o['corrected_global_change_point']}
    info = {}
    def first_only(f, off_):
        g = np.zeros_like(f)
        for a, b in zip(off_[:-1], off_[1:]):
            i = np.flatnonzero(f[a:b])
            if len(i): g[a + i[0]] = True
        return g
    def peak_only(f, sc_, off_):
        g = np.zeros_like(f)
        for a, b in zip(off_[:-1], off_[1:]):
            if f[a:b].any(): g[a + int(np.argmax(sc_[a:b]))] = True
        return g
    gap_real = o['gap']
    s1p = F.r0_cols(rp, ap, offp) @ prm['weights1']; gap_syn = F.gap_flags(s1p, offp)
    RULES = {'first crossing': (lambda f, sc_, off_, gp: first_only(f, off_)),
             'peak if crossing': (lambda f, sc_, off_, gp: peak_only(f, sc_, off_)),
             'GAP and crossing': (lambda f, sc_, off_, gp: f & gp)}
    for rname, rule in RULES.items():
        sc = real['G']; ssyn = syn['G']
        ref = ssyn[clean_rows][gap_syn[clean_rows]] if rname.startswith('GAP') else ssyn[clean_rows]
        curve = []
        for b in BETAS:
            t = -np.inf if b >= 1 else (ref.max() if b <= 0 else np.quantile(ref, 1 - b))
            curve.append(pseudo_metric(bench, rule(ssyn > t, ssyn, offp, gap_syn), offp, meta['kerr'], meta['sub']))
        curve = np.array(curve); best = BETAS[np.flatnonzero(curve >= curve.max() - 1e-12)].max()
        tau = -np.inf if best >= 1 else (ref.max() if best <= 0 else float(np.quantile(ref, 1 - best)))
        arms[f'{rname} synthetic tau'] = rule(sc > tau, sc, off, gap_real)
        info[rname] = dict(beta=float(best), tau=float(tau), pseudo_max=round(float(curve.max()), 2))
    for name, sc in {}.items():
        ref = None
        curve = []
        for b in BETAS:
            t = -np.inf if b >= 1 else (ref.max() if b <= 0 else np.quantile(ref, 1 - b))
            curve.append(pseudo_metric(bench, syn[name] > t, offp, meta['kerr'], meta['sub']))
        curve = np.array(curve); best = BETAS[np.flatnonzero(curve >= curve.max() - 1e-12)].max()
        tau = -np.inf if best >= 1 else (ref.max() if best <= 0 else float(np.quantile(ref, 1 - best)))
        arms[f'{name} synthetic tau'] = sc > tau
        vals = np.array([sc[a:b].max() for a, b in zip(off[:-1], off[1:])]) if bench == 'processbench' else sc
        o_ = np.sort(vals)[::-1]; tc = (o_[k - 1] + o_[k]) / 2
        arms[f'{name} SynCal count'] = sc > tc
        info[name] = dict(beta=float(best), tau=float(tau), pseudo_max=round(float(curve.max()), 2))
    scs, res = {}, {}
    for name, flags in arms.items():
        pred = LL.pb_predict(flags, off)
        scs[name] = RA.score_flags(data, flags, boot.W, boot.gi, pred)
        res[name] = dict(value=round(float(scs[name]['_boot'][metric][0]), 2), units=F.units(bench, flags, off))
        if name != 'SynCal':
            d = scs[name]['_boot'][metric] - scs['SynCal']['_boot'][metric]
            res[name].update(vs_syncal=round(float(d[0]), 2), ci=[round(x, 2) for x in LL.ci(d)],
                             share_le0=round(float(np.mean(d[1:] <= 0)), 4))
    out[bench] = dict(n_pairs=int(n), calibration=info, arms=res)
    print('==', bench, 'dev', len(off) - 1, 'answers; pairs', n, 'SynCal units', k)
    for nm, r in info.items():
        print('   tau', nm, r)
    for nm, r in res.items():
        print(f'  {nm:24s}', r)
(Path(__file__).parent / 'onescore_prmb_rules.json').write_text(json.dumps(out, indent=1))
