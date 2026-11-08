"""GSP (frozen recipe C4U-parisi-within-jaffe-cross-v1) on ProcessBench, 4 PRMs, and the first-error rule study.

CPU only, stored data, no inference. ProcessBench has been inspected before: every number is development evidence.
One PRM per cell; nothing is pooled across PRMs. Labels (processbench_gold.json) enter only (a) the evaluation and
(b) the declared label-calibrated rows, whose single threshold is chosen inside 5-fold cross-validation grouped by
source question (whitespace-normalised question text).

Inputs ($COLLECTION_DATA):
  processbench_raw/<PF>/bank_v3/{FEATURES,REWARDS}.npz       raw banks (Qwen-7B local; the other 3 from
                                                              c4u_processbench_inputs_v1, Drive upload 2026-11-08)
  processbench_scores/SCORES_<PF>.npz, SCORES_CHAIN_<PF>.npz  stored PRM risk and the Oct 22 fusion (CHAIN_N16)

R1 (as c4u_external_v1/run.py: load_cell / external_inputs / rank16):
  col 0 = answer-z of the PRM risk arm log((1-r)/r) (stored score__PRM), col 1 = (1-r) standardized over the cell,
  cols 2-17 = answer-z of the global rank->normal of the 16 raw N16 channels (digit channels over active steps).
  ab = {1: (1-r) > .5}. FU.c4u(c, X, ab) unchanged.

Rule = predicted first error is the first flagged step; no flagged step = "no error".

    python run.py            # gates, fits, rules, CV, bootstrap -> RESULTS.json, PARITY.json, TABLES.md
"""
import os
import sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '4')
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
RR = WT / 'results/rigorous_recipe_v1'
DATA = Path(os.environ['COLLECTION_DATA'])
sys.path.insert(0, str(RR))


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


FU = _load('c4u_frozen', RR / 'frozen_c4u/c4u.py')                    # the frozen recipe (unchanged)
E = FU.E                                                               # evaluate_collection: answer_z, topk_flags
AR = _load('arpz_bundle', DATA / 'auto_raw_plus_z_bundle/code/auto_raw_plus_z.py')   # rank_gauss, N16, DIG
PM = _load('pb_metrics_vendor', WT / 'results/prm_sub5_all_benchmarks_v1/vendor/pb_metrics.py')
EP_DIR = WT / 'results/prm_sub5_all_benchmarks_v1/vendor'
sys.path.insert(0, str(EP_DIR))
EP = _load('eval_processbench_vendor', EP_DIR / 'eval_processbench.py')   # avg_f1_counts (bootstrap)

PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PF = {'qwen_prm_7b': 'qwen_prm'}
RAW = DATA / 'processbench_raw'
SCO = DATA / 'processbench_scores'
UPL = DATA / 'c4u_processbench_inputs_v1'
GOLD = {g['uid']: g for g in json.loads((WT / 'results/prm_boost_processbench_v1/local/processbench_gold.json').read_text())}
ANSWERS = WT / 'results/prm_boost_processbench_v1/inputs/answers.json'
PUBLISHED = {'qwen_prm_7b': 73.5, 'qwen_prm_72b': 78.3, 'pure_prm': 57.5, 'rlhflow_prm': 28.4}
FOLDS, GRID, DRAWS, SEED = 5, 201, 1000, 20261108
PAR = []


def pf(prm):
    return PF.get(prm, prm)


def gate(name, got, ref, tol=1e-6):
    ok = abs(float(got) - float(ref)) <= tol
    PAR.append(dict(check=name, got=float(got), ref=float(ref), diff=float(abs(float(got) - float(ref))), ok=ok))
    print(('PASS ' if ok else 'FAIL ') + name, float(got), float(ref), flush=True)
    assert ok, f'GATE FAIL {name}'


def gate_true(name, ok, detail=''):
    PAR.append(dict(check=name, got=1.0 if ok else 0.0, ref=1.0, diff=0.0 if ok else 1.0, ok=bool(ok), detail=str(detail)))
    print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
    assert ok, f'GATE FAIL {name} {detail}'


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- inputs + gates
def masked_az(x, off, mask=None):                                       # = c4u_external_v1/run.py:masked_az
    out = np.zeros(len(x))
    for a, b in zip(off[:-1], off[1:]):
        m = np.ones(b - a, bool) if mask is None else mask[a:b]; v = x[a:b][m]
        if len(v) and v.std() > 0:
            out[a:b][m] = (v - v.mean()) / v.std()
    return out


def rank16(V, names, act):                                              # = c4u_external_v1/run.py:rank16
    return np.column_stack([AR.rank_gauss(V[:, names.index(n)], act[:, AR.DIG.index(n)] if n in AR.DIG else None)
                            for n in AR.N16])


def upload_gates():
    sums = {ln.split()[1]: ln.split()[0] for ln in (UPL / 'SHA256SUMS.txt').read_text().splitlines() if ln.strip()}
    for k, h in sums.items():
        gate_true(f'upload sha256 {k}', sha256(UPL / k) == h)
    for f in ('FEATURES.npz', 'REWARDS.npz', 'MANIFEST.json'):
        gate_true(f'qwen_prm upload == local bank {f}', sha256(UPL / 'qwen_prm/bank_v3' / f) == sha256(RAW / 'qwen_prm/bank_v3' / f))
    for p in PRMS[1:]:
        for f in ('FEATURES.npz', 'REWARDS.npz', 'MANIFEST.json'):
            gate_true(f'{pf(p)} placed bank {f} == upload', sha256(UPL / pf(p) / 'bank_v3' / f) == sha256(RAW / pf(p) / 'bank_v3' / f))


def load_cell(prm):
    """Bank + stored scores of one PRM, gated (request section 4). Returns the cell and R1."""
    d = RAW / pf(prm) / 'bank_v3'
    F = np.load(d / 'FEATURES.npz', allow_pickle=False); R = np.load(d / 'REWARDS.npz', allow_pickle=False)
    S = np.load(SCO / f'SCORES_{pf(prm)}.npz', allow_pickle=False); SC = np.load(SCO / f'SCORES_CHAIN_{pf(prm)}.npz', allow_pickle=False)
    man = json.loads((d / 'MANIFEST.json').read_text())
    gate_true(f'{prm} manifest labels_read false, 3400 records, 0 failed, features sha',
              man['labels_read'] is False and man['n_records'] == 3400 and man['n_failed_rows'] == 0
              and man['features_sha256'] == sha256(d / 'FEATURES.npz'))
    uids, off = F['uids'].astype(str), F['offsets'].astype(np.int64); ne = F['nonempty'].astype(bool)
    lens = F['nonempty_lengths'].astype(int)
    gate_true(f'{prm} layout: uids/nonempty/lengths equal in bank, rewards, SCORES, SCORES_CHAIN',
              all(np.array_equal(uids, X['uids'].astype(str)) for X in (R, S, SC))
              and all(np.array_equal(ne, X['nonempty'].astype(bool)) for X in (S, SC))
              and all(np.array_equal(lens, X['nonempty_lengths']) for X in (R, S, SC)))
    gate_true(f'{prm} every step non-empty, offsets = cumsum(lengths)', ne.all() and np.array_equal(off, np.r_[0, np.cumsum(lens)]))
    gate_true(f'{prm} step counts == gold n_steps', all(GOLD[u]['n_steps'] == n for u, n in zip(uids, lens)))
    gate_true(f'{prm} native_valid equal in SCORES and SCORES_CHAIN', np.array_equal(S['native_valid'], SC['native_valid']))
    r = R['rewards'].astype(float); prm_risk = S['score__PRM'].astype(float)
    gate_true(f'{prm} score__PRM identical in SCORES and SCORES_CHAIN', np.array_equal(prm_risk, SC['score__PRM']))
    p = np.clip(1 - r, 1e-6, 1 - 1e-6)
    gate(f'{prm} score__PRM == log((1-r)/r) of the bank rewards', np.abs(np.log(p / (1 - p)) - prm_risk).max(), 0, 1e-9)
    same_order = all(np.array_equal(np.argsort(-(1 - r[a:b]), kind='stable'), np.argsort(-prm_risk[a:b], kind='stable'))
                     for a, b in zip(off[:-1], off[1:]))
    gate_true(f'{prm} 1-reward has the same within-answer order as score__PRM', same_order)
    names = [str(x) for x in F['names']]; V = F['values'].astype(float); act = F['digit_active'].astype(bool)
    gate_true(f'{prm} all 16 N16 channels present', all(n in names for n in AR.N16))
    Z = np.column_stack([masked_az(V[:, names.index(n)], off, act[:, AR.DIG.index(n)] if n in AR.DIG else None) for n in AR.N16])
    # Stored channels for ProcessBench are not on the Mac; MEAN_N16 = mean of the 16 oriented answer-z channels
    # (score_chain_pb.py @06d1a125 line 99), so the raw answer-z must reproduce it with coefficients +-1/16.
    # The request's gate covers answers that are not constant: an answer where some channel has identical raw values
    # gets z = 0 in the stored build, but masked_az can return +-1 there because the float mean leaves a tiny std
    # (Qwen-72B math-700, top15_turnover). Those answers are excluded here and listed.
    mean = SC['score__MEAN_N16'].astype(float)
    raw16 = np.column_stack([V[:, names.index(n)] for n in AR.N16])
    const = np.zeros(len(lens), bool)
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        # a channel with identical raw values whose float mean leaves std > 0 (z = noise / noise, not 0)
        const[i] = bool(((np.ptp(raw16[a:b], 0) == 0) & (np.abs(Z[a:b]).max(0) > 0)).any())
    rows = ~np.repeat(const, lens)
    coef, *_ = np.linalg.lstsq(Z[rows], mean[rows], rcond=None)
    sgn = np.sign(coef)
    gate(f'{prm} stored MEAN_N16 regressed on raw answer-z (non-constant answers): max |16*|coef| - 1|',
         np.abs(16 * np.abs(coef) - 1).max(), 0, 1e-5)
    gate(f'{prm} stored MEAN_N16 == mean of sign-oriented raw answer-z, non-constant answers (max abs diff)',
         np.abs(Z[rows] @ sgn / 16 - mean[rows]).max(), 0, 1e-5)
    PAR.append(dict(check=f'{prm} answers excluded from the channel gate (a channel constant up to float noise)',
                    got=float(const.sum()), ref=0.0, diff=0.0, ok=True,
                    detail=dict(uids=[str(u) for u in uids[const]],
                                max_abs_diff_on_them=float(np.abs(Z[~rows] @ sgn / 16 - mean[~rows]).max()) if const.any() else 0.0)))
    # R1
    G = rank16(V, names, act)
    Zr = np.column_stack([E.answer_z(G[:, j], off) for j in range(16)])
    zp = E.answer_z(prm_risk, off); raw = 1. - r
    X = np.column_stack([zp, (raw - raw.mean()) / raw.std(), Zr])
    gate_true(f'{prm} R1 finite, 18 columns', np.isfinite(X).all() and X.shape == (off[-1], 18), X.shape)
    c = SimpleNamespace(off=off, ids=uids, bench='processbench', prm=prm)
    lab = np.array([GOLD[u]['label'] for u in uids]); sub = np.array([GOLD[u]['subset'] for u in uids])
    nat = S['native_valid'].astype(int) == 0
    native = prm_risk > 0                       # ProcessBench rule: reward < 0.5 (eval_processbench.decisions)
    return dict(c=c, X=X, ab={1: raw > .5}, off=off, lens=lens, uids=uids, labels=lab, subsets=sub, r=r,
                PRM=prm_risk, CHAIN=SC['score__CHAIN_N16'].astype(float), native=native, native_adapter=nat,
                input_sha=dict(features=sha256(d / 'FEATURES.npz'), rewards=sha256(d / 'REWARDS.npz'),
                               scores=sha256(SCO / f'SCORES_{pf(prm)}.npz'), chain=sha256(SCO / f'SCORES_CHAIN_{pf(prm)}.npz')))


# ----------------------------------------------------------------------------------------------- rules
def preds_from_flags(off, F):
    return np.array([PM.first_flag(F[a:b]) for a, b in zip(off[:-1], off[1:])])


def first_above(off, s, t):
    return preds_from_flags(off, s > t)


def topk_first(off, s, k):
    return preds_from_flags(off, E.topk_flags(s, off, k))


def nc_preds(D, s):
    F, info = PM.nc_flags(D['lens'], np.ones(D['off'][-1], bool), D['native'], s)
    return preds_from_flags(D['off'], F), info


def metrics(D, preds):
    o = PM.official(D['labels'], preds, D['subsets'])
    sub = {s: o[s] for s in PM.SUBSETS}
    return dict(avg_f1=o['average']['f1'],
                error_acc=float(np.mean([sub[s]['error_acc'] for s in PM.SUBSETS])),
                correct_acc=float(np.mean([sub[s]['correct_acc'] for s in PM.SUBSETS])),
                pred_no_error_share=float(np.mean(preds == PM.NO_ERROR)),
                subsets={s: {k: sub[s][k] for k in ('f1', 'error_acc', 'correct_acc', 'n_error', 'n_correct')} for s in PM.SUBSETS})


def clusters(uids):
    q = {a['uid']: PM.norm_question(a['question']) for a in json.loads(ANSWERS.read_text())}
    return np.array([q[u] for u in uids])


def cv_threshold(D, s, groups):
    """Label-calibrated: one global threshold on score s, chosen on 4 folds by average F1, applied to the 5th.
    Grid = 201 quantiles of the training-fold scores plus +inf (never flag). GroupKFold by question."""
    off, lab, sub = D['off'], D['labels'], D['subsets']; na = len(off) - 1
    aid = np.repeat(np.arange(na), np.diff(off))
    # first step above t, for every t at once: per answer the running max from the start defines it
    preds = np.full(na, -9); chosen = []
    for tr, te in GroupKFold(FOLDS).split(np.zeros(na), groups=groups):
        rows = np.isin(aid, tr)
        grid = np.r_[np.unique(np.quantile(s[rows], np.linspace(0, 1, GRID))), np.inf]
        best = (-1., None)
        for t in grid:
            p = first_above(off, s, t)
            f = PM.official(lab[tr], p[tr], sub[tr])['average']['f1']
            if f > best[0] + 1e-12:
                best = (f, t)
        chosen.append(dict(threshold=float(best[1]), train_avg_f1=float(best[0]),
                           train_quantile=float((s[rows] <= best[1]).mean())))
        preds[te] = first_above(off, s, best[1])[te]
    assert (preds != -9).all()
    return preds, chosen


def boot(D, groups, P, pairs):
    rng = np.random.default_rng(SEED)
    W = PM.clustered_counts(D['subsets'], groups, rng, DRAWS)
    f = {k: EP.avg_f1_counts(W, D['labels'], v, D['subsets']) for k, v in P.items()}
    out = []
    for a, b in pairs:
        d = f[a] - f[b]
        pa = PM.official(D['labels'], P[a], D['subsets'])['average']['f1']; pb = PM.official(D['labels'], P[b], D['subsets'])['average']['f1']
        out.append(dict(contrast=f'{a} - {b}', delta=float(pa - pb), ci_low=float(np.quantile(d, .025)),
                        ci_high=float(np.quantile(d, .975))))
    return out


REF = {(r['prm'], r['arm']): float(r['value']) for r in csv.DictReader(open(WT / 'results/bracha_lr_transfer_v1/RESULTS.csv'))
       if r['benchmark'] == 'processbench' and r['telemetry'] == 'backbone' and r['metric'] in ('avg_f1_NC', 'avg_f1_native')}


def run_cell(prm):
    t0 = time.time()
    D = load_cell(prm); off = D['off']
    # ---- parity: the PRM alone (native) and the Oct 22 fusion (CHAIN_N16, NC) reproduce bracha_lr_transfer_v1
    p_nat = preds_from_flags(off, D['native'])
    gate(f'{prm} parity PRM native avg F1 vs bracha_lr_transfer_v1', metrics(D, p_nat)['avg_f1'], REF[(prm, 'PRM native')], 1e-6)
    p_chain_nc, _ = nc_preds(D, D['CHAIN'])
    gate(f'{prm} parity Oct-22 fusion CHAIN_N16 NC avg F1 vs bracha_lr_transfer_v1', metrics(D, p_chain_nc)['avg_f1'],
         REF[(prm, 'CHAIN_N16')], 1e-6)
    # ---- GSP (frozen C4.U), unchanged
    try:
        g = FU.c4u(D['c'], D['X'], D['ab'])
    except FU.RecipeFailure as e:
        return dict(prm=prm, recipe_failure=str(e))
    rank, P, k, prev = g['rank'], g['posterior'], g['k'], g['prevalence']
    flags_hash = hashlib.sha256(np.ascontiguousarray(g['flags']).tobytes()).hexdigest()
    scores = {'GSP': rank, 'PRM': D['PRM'], 'Oct22': D['CHAIN']}
    groups = clusters(D['uids'])
    preds, info = {}, {}
    # label-free rules
    preds['PRM | native (reward < .5)'] = p_nat
    preds['Oct22 | NC (PRM gate + count, Oct22 order)'] = p_chain_nc
    preds['GSP | own count (frozen flags)'] = preds_from_flags(off, g['flags'])
    preds['GSP | NC (PRM gate + count, GSP order)'], info['GSP_NC'] = nc_preds(D, rank)
    preds['GSP | posterior > .5'] = first_above(off, P, .5)
    for nm, s in scores.items():
        q = float(np.quantile(s, 1 - prev))
        preds[f'{nm} | score > quantile(1 - GSP prevalence)'] = first_above(off, s, q)
        info[f'{nm}_prev_threshold'] = q
        if nm != 'GSP':
            preds[f'{nm} | GSP count, {nm} order'] = topk_first(off, s, k)
    # label-calibrated (grouped 5-fold CV, one global threshold)
    cv = {}
    for nm, s in list(scores.items()) + [('GSP posterior', P)]:
        preds[f'{nm} | CV threshold (label-calibrated)'], cv[nm] = cv_threshold(D, s, groups)
    rows = {k_: metrics(D, v) for k_, v in preds.items()}
    for k_ in rows:
        rows[k_]['access'] = 'label-calibrated (grouped 5-fold CV)' if 'CV threshold' in k_ else 'label-free'
    wa = {nm: float(np.nanmean(PM.within_auc_per_answer(D['labels'], D['lens'], s))) for nm, s in
          list(scores.items()) + [('GSP posterior', P)]}
    lf = [k_ for k_ in rows if rows[k_]['access'] == 'label-free' and k_.startswith('GSP')]
    pairs = [(k_, 'PRM | native (reward < .5)') for k_ in lf + ['PRM | score > quantile(1 - GSP prevalence)']] + \
            [('GSP | NC (PRM gate + count, GSP order)', 'Oct22 | NC (PRM gate + count, Oct22 order)'),
             ('GSP | CV threshold (label-calibrated)', 'PRM | CV threshold (label-calibrated)')]
    B = boot(D, groups, preds, pairs)
    print(prm, f'{time.time() - t0:.0f}s', {k_: round(v['avg_f1'], 1) for k_, v in rows.items()}, flush=True)
    return dict(prm=prm, published_prm_avg_f1=PUBLISHED[prm], rules=rows, within_auc=wa, bootstrap=B, cv=cv,
                gsp=dict(prevalence=prev, n_groups=len(g['groups']), groups=[x.tolist() for x in g['groups']],
                         anchor_group=g['anchor_group'], psi=np.asarray(g['psi']).tolist(), eta=np.asarray(g['eta']).tolist(),
                         c4_sign=g['c4_sign'].tolist(), unassigned=g['unassigned'], flags_sha256=flags_hash,
                         mean_count=float(k.mean()), zero_count_share=float((k == 0).mean()),
                         posterior_gt_half_step_share=float((P > .5).mean()),
                         gold_error_answer_share=float((D['labels'] != PM.NO_ERROR).mean())),
                info=info, input_sha=D['input_sha'], seconds=time.time() - t0)


def main():
    upload_gates()
    out = {'recipe_id': FU.RECIPE_ID, 'c4u_sha256': sha256(RR / 'frozen_c4u/c4u.py'),
           'gold_sha256': sha256(WT / 'results/prm_boost_processbench_v1/local/processbench_gold.json'),
           'note': 'Development evidence: ProcessBench was inspected before. Not confirmation.',
           'cells': {}}
    for prm in PRMS:
        out['cells'][prm] = run_cell(prm)
    out['parity'] = PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))
    (HERE / 'PARITY.json').write_text(json.dumps(PAR, indent=1, default=float))
    print('DONE', sum(p['ok'] for p in PAR), 'of', len(PAR), 'gates pass')


if __name__ == '__main__':
    main()
