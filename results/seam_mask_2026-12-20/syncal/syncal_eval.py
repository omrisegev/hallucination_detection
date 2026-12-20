"""Seam mask + no despike inside frozen SynCal-corrected-simple-v1: BASE vs FIX (PREREG_SYNCAL.md). CPU.

Per arm and benchmark: stages 3-4 of run_any.py (frozen functions, imported, not edited) on the DEV half of the C
answers and the dev synthetic pairs (V3/V4 exist only for dev parents); stage 5 applies the dev-fitted parameters and
TAU unchanged to the dev half and to the test half. Labels are read only after every fit and TAU is fixed.

    python -B syncal_eval.py repro | dev | test
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'results/syncal_simple_frozen_v1_2026-12-03'))
import run_any as RA  # noqa: E402  (installs the audit, imports the frozen recipe F, simple S and the snapshot ssl_lib L)
import ssl_data as D  # noqa: E402  (snapshot, on sys.path via run_any)

F, S, L = RA.F, RA.S, RA.L
W_BASE = Path(r'C:\Users\omris\TAU\hd_collection_data\ssl_one_experiment_v1')
GOLD = ROOT / 'results/prm_boost_processbench_v1/local/processbench_gold.json'
SYN = ROOT / 'results/ssl_drop_energy_js_dev_v1_2026-11-26/inputs'
STEPS = HERE.parent / 'steps'
DRAWS, SEED = 2000, 0
BENCHES = ('processbench', 'prmbench')
RES = HERE / 'RESULTS_SYNCAL.json'


def paths(arm, b):
    if arm == 'BASE':
        c = W_BASE / f'steps/STEPS_{b}_C.npz'
        v = {x: SYN / f'steps/STEPS_{b}_{x}.npz' for x in ('V3', 'V4')}
    else:
        c = STEPS / f'STEPS_{b}_FIX.npz'
        v = {x: STEPS / f'STEPS_{b}_{x}_FIX.npz' for x in ('V3', 'V4')}
    return c, {x: (v[x], SYN / f'inputs/SIDECAR_{b}_{x}.jsonl') for x in v}


def fit_arm(arm, b, split):
    cpath, vpaths = paths(arm, b)
    f = RA.load_steps(cpath)
    side = np.array([split[b][u][1] for u in f['uids']])
    pools = {h: F.pool(b, f['offsets'], f['nonempty'], f['stats'], f['step5'], f['digit_active'], side == h)
             for h in ('dev', 'test')}
    c = pools['dev']
    fit = RA.stage3(c)
    variants = {x: (RA.load_steps(p), RA.read_sidecar(s)) for x, (p, s) in vpaths.items()}
    rp, ap, meta, counts = RA.pair_pools(b, c, f['uids'][side == 'dev'], variants, 'prefix')
    syncal, simple = RA.stage4(b, fit, rp, ap, meta)
    out = {}
    for h, p in pools.items():
        raw, act, off = F.readout(p), p['act'], p['off']
        g = F.rankgauss(F.center_trio(raw, off, fit['table']), act, fit['refsc']) @ fit['weights_corrected']
        gap = F.gap_flags(F.r0_cols(raw, act, off) @ fit['weights1'], off)
        out[h] = dict(uids=f['uids'][side == h], off=off, g=g, gap=gap)
    rec = dict(TAU=simple['tau'], beta=simple['beta'], pseudo_metric_max=simple['pseudo_metric_max'],
               n_pairs=int(meta['n_pairs']), pair_counts=counts, syncal_tau=syncal['tau'],
               weights_corrected=dict(zip(F.N16, np.round(fit['weights_corrected'], 6).tolist())),
               lsml=dict(corrected_K=fit['fit']['corrected'].get('K') if isinstance(fit['fit']['corrected'], dict) else None))
    return fit, simple['tau'], syncal['tau'], out, rec


def params_check(b, fit, syncal_tau, tau):
    """BASE only: the dev-mask fit must equal the frozen PARAMS (accepted 2026-12-05 rule) and TAU (1e-12)."""
    arrays = RA.params_arrays(b, fit, syncal_tau)
    with np.load(S.CGCP / f'PARAMS_{b}.npz', allow_pickle=False) as z:
        frozen = {k: z[k] for k in z.files}
    worst = {}
    for k in frozen:
        a, f = np.asarray(arrays[k]), frozen[k]
        if a.dtype.kind in 'fbi' and a.shape == f.shape:
            d = float(np.max(np.abs(a.astype(float) - f.astype(float)))) if a.size else 0.
        else:
            d = 0. if a.tobytes() == f.tobytes() else np.inf
        tol = 1e-12 if k in RA.TOLERANT_KEYS else 0.
        if d > tol:
            worst[k] = d
    return dict(arrays_failed=worst, TAU_abs_diff=abs(tau - S.TAU[b]),
                status='PASS' if not worst and abs(tau - S.TAU[b]) <= 1e-12 else 'FAIL')


def labels(b, split):
    gold = {g['uid']: g for g in json.load(open(GOLD))}
    lab = json.load(open(W_BASE / 'inputs/prmbench_C_labels.json'))
    return D.load_pool(W_BASE, b, 'C', split, gold, lab)


def per_answer(b, P, o, tau):
    if b == 'processbench':
        flags = o['g'] > tau
        pred = L.pb_predict(flags, o['off'])
        am = np.array([int(np.argmax(o['g'][a:z])) for a, z in zip(o['off'][:-1], o['off'][1:])])
        return dict(pred=pred, argmax=am, flags=flags)
    flags = o['gap'] & (o['g'] > tau)
    return dict(C=L.counts_by_answer(P.err, flags, P.keep, P.off), flags=flags)


def metrics(b, P, q, Wd):
    """Wd: (draws, answers) weights; row of ones = point estimate. Returns dict of arrays (draws,)."""
    if b == 'prmbench':
        return dict(PRMScore=L.official_from_counts(Wd @ q['C']))
    lab, pred, wrong = P.lab, q['pred'], P.lab != -1
    hitF = (pred == lab).astype(float); clean_ok = (pred == -1).astype(float)
    f1 = []
    for s in L.SUBSETS:
        e, k = (P.sub == s) & wrong, (P.sub == s) & ~wrong
        ea = 100 * (Wd[:, e] @ hitF[e]) / Wd[:, e].sum(1); ca = 100 * (Wd[:, k] @ clean_ok[k]) / Wd[:, k].sum(1)
        f1.append(np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-300), 0.))
    We = Wd * wrong
    return dict(F1=np.mean(f1, 0),
                hit1=100 * (We @ (q['argmax'] == lab)) / We.sum(1),
                early_alarm=100 * (We @ ((pred >= 0) & (pred < lab))) / We.sum(1),
                first_flag_step0_all=100 * (Wd @ (pred == 0)) / Wd.sum(1),
                first_flag_step0_wrong=100 * (We @ (pred == 0)) / We.sum(1),
                opened_all=100 * (Wd @ (pred >= 0)) / Wd.sum(1))


def draws(P):
    u, gi = np.unique(P.group, return_inverse=True)
    rng = np.random.default_rng(SEED); G = len(u)
    Wg = np.vstack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(DRAWS)]).astype(float)
    return Wg[:, gi]


def main(stage):
    split = json.load(open(W_BASE / 'inputs/SPLIT.json'))
    R = json.load(open(RES)) if RES.exists() else {}
    if stage != 'repro':
        assert R.get('reproduction', {}).get('status') == 'PASS', 'reproduction first'
        if stage == 'test':
            assert 'dev' in R, 'dev first'
    arms = ('BASE',) if stage == 'repro' else ('BASE', 'FIX')
    fits = {(a, b): fit_arm(a, b, split) for a in arms for b in BENCHES}       # every fit before any label
    if stage == 'repro':
        rep = {}
        for b in BENCHES:
            fit, tau, stau, out, rec = fits[('BASE', b)]
            P = labels(b, split)
            Pd = P.subset(P.side == 'dev'); o = out['dev']
            assert (Pd.uids == o['uids']).all() and (Pd.off == o['off']).all()
            q = per_answer(b, Pd, o, tau)
            v = (L.pb_metrics(q['pred'], Pd.lab, Pd.sub)['average F1'] if b == 'processbench'
                 else L.prmscore(Pd.err, q['flags'], Pd.keep, Pd.off))
            vw = float(metrics(b, Pd, q, np.ones((1, len(Pd.uids))))['F1' if b == 'processbench' else 'PRMScore'][0])
            rep[b] = dict(params=params_check(b, fit, stau, tau), TAU=tau, dev_metric=round(v, 4),
                          weighted_code_same=abs(v - vw) < 1e-9, n_pairs=rec['n_pairs'])
        want = dict(processbench=46.90, prmbench=69.03)
        ok = all(rep[b]['params']['status'] == 'PASS' and abs(rep[b]['dev_metric'] - want[b]) <= .01
                 and rep[b]['weighted_code_same'] for b in BENCHES)
        R['reproduction'] = dict(BASE=rep, stored_dev=want, status='PASS' if ok else 'FAIL')
        print(json.dumps(R['reproduction'], indent=1, default=str))
    else:
        R.setdefault('fits', {})
        res = {}
        for b in BENCHES:
            P = labels(b, split); Ph = P.subset(P.side == stage)
            Wd = np.vstack([np.ones(len(Ph.uids)), draws(Ph)])
            m = {}
            for a in arms:
                fit, tau, stau, out, rec = fits[(a, b)]
                o = out[stage]
                assert (Ph.uids == o['uids']).all() and (Ph.off == o['off']).all()
                m[a] = metrics(b, Ph, per_answer(b, Ph, o, tau), Wd)
                R['fits'][f'{a}_{b}'] = rec
            res[b] = dict(answers=int(len(Ph.uids)), groups=int(len(np.unique(Ph.group))), metrics={})
            if b == 'processbench':
                res[b]['wrong_answers'] = int((Ph.lab != -1).sum())
            for k in m['BASE']:
                d = m['FIX'][k][1:] - m['BASE'][k][1:]
                res[b]['metrics'][k] = dict(BASE=round(float(m['BASE'][k][0]), 3), FIX=round(float(m['FIX'][k][0]), 3),
                                            delta=round(float(m['FIX'][k][0] - m['BASE'][k][0]), 3),
                                            ci95=[round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)])
        R[stage] = res
        print(json.dumps(res, indent=1))
        if stage == 'test':
            f1 = res['processbench']['metrics']['F1']; p = res['prmbench']['metrics']['PRMScore']
            go = f1['ci95'][0] > 0 and p['delta'] >= -.3
            R['verdict'] = dict(rule='GO if PB test F1 delta CI lower bound > 0 AND PRMBench test PRMScore delta >= -0.3',
                                pb_f1_delta=f1['delta'], pb_f1_ci=f1['ci95'], prmb_prmscore_delta=p['delta'],
                                verdict='GO' if go else 'NO-GO')
            print(json.dumps(R['verdict'], indent=1))
    json.dump(R, open(RES, 'w'), indent=1, default=str)


if __name__ == '__main__':
    main(sys.argv[1])
