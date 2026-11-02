"""count_calibration_v1, as frozen in PROTOCOL.json. Stage 1: are the step scores probabilities (calibration of six
sources on PRMBench)? Stage 2: for the sources that pass, convert p into flags (how many steps per answer) and compare
with GAP on the same score. CPU only, stored scores.

    python calib.py      # -> STAGE1.json, STAGE2.json, RELIABILITY.json, PLATT.csv, run.log
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import csv, itertools, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'binary_voters_ensemble_v1'))
import ensemble as M  # noqa: E402
S1, K, S8, E = M.S1, M.K, M.S8, M.E
from spectral_utils.binary_view_estimation import spectral_binary, dawid_skene_binary  # noqa: E402

PROT = json.loads((HERE / 'PROTOCOL.json').read_text())
REF = json.loads((HERE.parent / 'binary_voters_ensemble_v1/RESULTS.json').read_text())
REF_EXT = json.loads((HERE.parent / 'binary_voters_ensemble_v1/EXTENSION.json').read_text())
GATE = dict(ece=.03, prev=.02, count_bias=.30)
REPS, SEED, PLATT_K = 20, 20261101, (50, 200)
sig = lambda x: 1 / (1 + np.exp(-x))
logit = lambda p: np.log(p / (1 - p))


# ---------------- data ----------------
def load():
    src, c0 = {}, None
    for p in M.PRMS:
        c = E.load('prmbench', p); c0 = c0 or c
        assert list(c.ids) == list(c0.ids) and np.array_equal(c.off, c0.off) and np.array_equal(c.err, c0.err)
        src[f'PRM_{p}'] = E.answer_z(c.arms[K.prm_arm(c)], c.off); src[f'TELE_{p}'] = c.arms['TELE_N16']
    c = c0; names = list(src)
    C8 = np.column_stack([E.answer_z(src[n], c.off) for n in names])
    V = np.column_stack([np.where(M.gap_flags(c, src[n]), 1., -1.) for n in names])
    return c, names, C8, V


# ---------------- stage 1 ----------------
def calibration(c, p, steps=None, answers=None):
    keep = c.keep.astype(bool) if steps is None else c.keep.astype(bool) & steps
    y = c.err[keep].astype(float); q = p[keep]
    order = np.argsort(q, kind='stable'); bins = np.array_split(order, 15)
    rel = [dict(p=float(q[b].mean()), obs=float(y[b].mean()), n=int(len(b))) for b in bins]
    ece = float(sum(r['n'] * abs(r['p'] - r['obs']) for r in rel) / len(q))
    ka = c.keep[c.off[:-1]].astype(bool) if answers is None else c.keep[c.off[:-1]].astype(bool) & answers
    kh = np.add.reduceat(np.where(c.keep, p, 0.), c.off[:-1]); kt = np.add.reduceat((c.err & c.keep).astype(float), c.off[:-1])
    return dict(ece=ece, prev_est=float(q.mean()), prev_true=float(y.mean()), prev_err=float(q.mean() - y.mean()),
                count_bias=float((kh - kt)[ka].mean()), count_mae_pcc=float(np.abs(np.maximum(np.rint(kh), 1) - kt)[ka].mean()),
                passes=bool(ece <= GATE['ece'] and abs(q.mean() - y.mean()) <= GATE['prev'] and abs((kh - kt)[ka].mean()) <= GATE['count_bias'])), rel


def emq(p, pi0, iters=1000):
    pi = pi0
    for _ in range(iters):
        a = (pi / pi0) * p; b = ((1 - pi) / (1 - pi0)) * (1 - p); q = a / (a + b)
        if abs(q.mean() - pi) < 1e-10:
            break
        pi = q.mean()
    return q, float(pi)


def gmm(X, err_col_mean):
    g = GaussianMixture(2, covariance_type='full', n_init=5, random_state=0).fit(X)
    e = int(np.argmax(g.means_ @ err_col_mean))
    return g.predict_proba(X)[:, e], dict(weights=g.weights_.tolist(), means=g.means_.tolist(), error_component=e)


def label_free_sources(c, names, C8, V):
    ia = names.index(M.ANCHOR)
    ds = dawid_skene_binary(V, anchor=ia); p_ds = sig(ds['logodds'])
    p_emq, pi_emq = emq(p_ds, ds['prevalence'])
    sp = spectral_binary(V, anchor=ia)
    r = (V > 0).mean(0); pis = (r - (1 - sp['eta'])) / (sp['psi'] + sp['eta'] - 1)
    pi_pacc = float(np.clip(pis.mean(), 1e-3, 1 - 1e-3))
    p_pacc = sig(logit(np.clip(p_ds, 1e-12, 1 - 1e-12)) + logit(pi_pacc) - logit(ds['prevalence']))
    lsml, _ = S8.fit(C8, anchor=C8.mean(1))
    p_g1, i_g1 = gmm(lsml[:, None], np.ones(1))
    p_g8, i_g8 = gmm(C8, np.ones(C8.shape[1]))
    info = dict(DS8=dict(prevalence=float(ds['prevalence'])), DS8_EMQ=dict(prevalence=pi_emq),
                DS8_PACC=dict(prevalence=pi_pacc, per_voter=pis.tolist()), GMM1_LSML8=i_g1, GMM8_FULL=i_g8)
    return {'DS8': p_ds, 'DS8_EMQ': p_emq, 'DS8_PACC': p_pacc, 'GMM1_LSML8': p_g1, 'GMM8_FULL': p_g8}, \
        dict(DS8=ds['logodds'], LSML8_cont=lsml), info


# ---------------- stage 2 ----------------
def pb_dist(q):
    d = np.zeros(len(q) + 1); d[0] = 1.
    for x in q:
        d[1:] = d[1:] * (1 - x) + d[:-1] * x; d[0] *= (1 - x)
    return d


def ef1_k(q, rng):
    """k maximizing expected per-answer mean(F1_valid, F1_error) for top-k by q; exact <= 12 steps else 4,000 draws."""
    n = len(q); o = np.argsort(-q, kind='stable'); q = q[o]
    if n <= 12:
        Y = np.array(list(itertools.product((0, 1), repeat=n)), bool); w = np.prod(np.where(Y, q, 1 - q), 1)
    else:
        Y = rng.random((4000, n)) < q; w = np.full(4000, 1 / 4000)
    best, bk = -1, 1
    for k in range(1, n + 1):
        F = np.zeros(n, bool); F[:k] = True                      # flagged = predicted error
        tp = (~Y & ~F).sum(1); fp = (Y & ~F).sum(1); tn = (Y & F).sum(1); fn = (~Y & F).sum(1)
        f1p = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(Y)), where=(2 * tp + fp + fn) > 0)
        f1n = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros(len(Y)), where=(2 * tn + fp + fn) > 0)
        v = float(w @ (f1p + f1n))
        if v > best:
            best, bk = v, k
    return bk


def plug_in(p, f):
    """Official PRMScore computed from expected counts (positive = valid step); label-free."""
    return float(E.official_from_counts(np.array([(1 - p)[~f].sum(), p[~f].sum(), p[f].sum(), (1 - p)[f].sum()]), 'prmbench'))


def conversions(c, p, steps=None):
    off = c.off; n_ans = len(off) - 1; rng = np.random.default_rng(0)
    use = np.ones(n_ans, bool) if steps is None else np.add.reduceat(steps.astype(int), off[:-1]) > 0
    ks = {m: np.ones(n_ans, int) for m in ('PCC', 'PB_MEDIAN', 'PB_MODE', 'EF1_ANSWER', 'LFDR_10', 'LFDR_20')}
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        if not use[j] or b == a:
            continue
        q = p[a:b]; d = pb_dist(q); cdf = np.cumsum(d)
        ks['PCC'][j] = max(1, int(np.rint(q.sum())))
        ks['PB_MEDIAN'][j] = max(1, int(np.searchsorted(cdf, .5)))
        ks['PB_MODE'][j] = max(1, int(np.argmax(d)))
        ks['EF1_ANSWER'][j] = ef1_k(q, rng)
        cm = np.cumsum(1 - np.sort(q)[::-1]) / np.arange(1, b - a + 1)
        for al, m in ((.10, 'LFDR_10'), (.20, 'LFDR_20')):
            ok = np.flatnonzero(cm <= al); ks[m][j] = int(ok[-1] + 1) if len(ok) else 1
    flags = {m: E.topk_flags(p, off, k) for m, k in ks.items()}
    sel = np.ones(len(p), bool) if steps is None else steps
    grid = np.unique(np.quantile(p[sel], np.linspace(0, 1, 1000)))
    top1 = E.topk_flags(p, off, 1)
    for m, extra in (('EPRM_GLOBAL', None), ('EPRM_GLOBAL_MIN1', top1)):
        best = max(grid, key=lambda t: plug_in(p[sel], ((p > t) if extra is None else ((p > t) | extra))[sel]))
        flags[m] = (p > best) if extra is None else ((p > best) | extra)
        ks[m] = float(best)
    return flags, ks


def stats_flags(c, p, f, ans_eval):
    keep = None
    wa = E.per_answer_auc(c.err, p, c.off, keep); wa[~ans_eval] = np.nan
    return wa, E.counts_by_answer(c, f) * ans_eval[:, None]


def count_mae(c, f, ans):
    k = np.add.reduceat((f & c.keep.astype(bool)).astype(int), c.off[:-1]); kt = np.add.reduceat((c.err & c.keep).astype(int), c.off[:-1])
    m = ans & c.keep[c.off[:-1]].astype(bool)
    return float(np.abs(k - kt)[m].mean()), float(k[m].mean()), float(kt[m].mean())


def stage2(c, p, ans_eval, Wa=None, steps=None):
    flags, ks = conversions(c, p, steps)
    flags['GAP'] = M.gap_flags(c, p)
    st = {m: stats_flags(c, p, f, ans_eval) for m, f in flags.items()}
    out = {}
    for m, f in flags.items():
        mae, kh, kt = count_mae(c, f, ans_eval)
        out[m] = dict(prmscore=S8.point(c, st[m])['gap_prmscore'], count_mae=mae, mean_flags=kh, mean_true=kt)
        if Wa is not None and m != 'GAP':
            out[m]['minus_GAP'] = S8.boot(c, st[m], st['GAP'], Wa)['official']
    out['EPRM_threshold'] = dict(no_min=ks['EPRM_GLOBAL'], min1=ks['EPRM_GLOBAL_MIN1'])
    return out


# ---------------- main ----------------
def main():
    c, names, C8, V = load()
    _, ans_eval = K.eval_rows(c, 'prmbench')
    P, scores, info = label_free_sources(c, names, C8, V)
    for name, s, ref in (('DS8 GAP', scores['DS8'], REF['points']['DS8']['gap_prmscore']),
                         ('LSML8_cont GAP', scores['LSML8_cont'], REF_EXT['points']['LSML8_cont']['gap_prmscore'])):
        S1.gate(name, S8.point(c, S8.stats(c, s, ans_eval))['gap_prmscore'], ref)
    s1, rel = {}, {}
    for n, p in P.items():
        s1[n], rel[n] = calibration(c, p); s1[n].update(info[n])
        print(f"{n:12s} ECE {s1[n]['ece']:.4f} prev {s1[n]['prev_est']:.3f}/{s1[n]['prev_true']:.3f} "
              f"count bias {s1[n]['count_bias']:+.3f} pass {s1[n]['passes']}", flush=True)

    # PLATT (labelled), per repetition on the test half
    ga = np.unique(np.asarray(c.groups), return_inverse=True)[1]; ng = ga.max() + 1
    ans_of_step = np.repeat(np.arange(len(c.ids)), np.diff(c.off)); keep_ans = c.keep[c.off[:-1]].astype(bool)
    lsml = scores['LSML8_cont']; prow, preps = [], {k: [] for k in PLATT_K}
    for rep in range(REPS):
        rng = np.random.default_rng(SEED + rep)
        test_g = rng.permutation(ng)[: ng // 2]; test = np.isin(ga, test_g)
        order = rng.permutation(np.flatnonzero(~test & keep_ans))
        for k in PLATT_K:
            tr = np.isin(ans_of_step, order[:k]) & c.keep.astype(bool)
            m = LogisticRegression(C=1e6, max_iter=5000).fit(lsml[tr, None], c.err[tr].astype(int))
            p = m.predict_proba(lsml[:, None])[:, 1]; steps = test[ans_of_step]
            cal, _ = calibration(c, p, steps, test)
            row = dict(rep=rep, k=k, **{f'cal_{a}': v for a, v in cal.items()}); preps[k].append((p, test, steps))
            prow.append(row)
    s1_platt = {}
    for k in PLATT_K:
        R = [r for r in prow if r['k'] == k]
        mean = {a: float(np.mean([r[f'cal_{a}'] for r in R])) for a in ('ece', 'prev_err', 'count_bias', 'count_mae_pcc')}
        mean['passes'] = bool(mean['ece'] <= GATE['ece'] and abs(mean['prev_err']) <= GATE['prev'] and abs(mean['count_bias']) <= GATE['count_bias'])
        mean['reps_passing'] = int(sum(r['cal_passes'] for r in R)); s1_platt[f'PLATT_{k}'] = mean
        print(f"PLATT_{k} mean ECE {mean['ece']:.4f} prev err {mean['prev_err']:+.3f} count bias {mean['count_bias']:+.3f} "
              f"pass {mean['passes']} ({mean['reps_passing']}/20 reps)", flush=True)
    (HERE / 'STAGE1.json').write_text(json.dumps(dict(gate=GATE, label_free=s1, platt=s1_platt), indent=1))
    (HERE / 'RELIABILITY.json').write_text(json.dumps(rel, indent=1))

    # stage 2, only for passing sources
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]; s2 = {}
    for n, p in P.items():
        if s1[n]['passes']:
            s2[n] = stage2(c, p, ans_eval, Wa)
            print(n, {m: round(v['prmscore'], 2) for m, v in s2[n].items() if 'prmscore' in v}, flush=True)
    for k in PLATT_K:
        name = f'PLATT_{k}'
        if not s1_platt[name]['passes']:
            continue
        R = []
        for rep, (p, test, steps) in enumerate(preps[k]):
            o = stage2(c, p, test, None, steps); o['GAP_LSML8'] = o['GAP']; R.append(o)
            print(name, 'rep', rep, {m: round(v['prmscore'], 2) for m, v in o.items() if 'prmscore' in v}, flush=True)
        methods = [m for m in R[0] if 'prmscore' in R[0][m]]
        s2[name] = {m: dict(prmscore_mean=float(np.mean([r[m]['prmscore'] for r in R])),
                            minus_GAP_mean=float(np.mean([r[m]['prmscore'] - r['GAP']['prmscore'] for r in R])),
                            wins_vs_GAP=int(sum(r[m]['prmscore'] > r['GAP']['prmscore'] for r in R)),
                            count_mae_mean=float(np.mean([r[m]['count_mae'] for r in R]))) for m in methods}
    read = dict(C1=any(v['passes'] for v in s1.values()),
                C2={n: v['EPRM_GLOBAL']['minus_GAP']['ci'][0] > 0 for n, v in s2.items() if not n.startswith('PLATT')},
                C3=(s2['PLATT_200']['EPRM_GLOBAL']['wins_vs_GAP'] >= 16) if 'PLATT_200' in s2 else None)
    (HERE / 'STAGE2.json').write_text(json.dumps(dict(results=s2, readings=read, parity=S1.PAR), indent=1))
    with open(HERE / 'PLATT.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, prow[0].keys()); w.writeheader(); w.writerows(prow)
    print(json.dumps(read, indent=1))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')
