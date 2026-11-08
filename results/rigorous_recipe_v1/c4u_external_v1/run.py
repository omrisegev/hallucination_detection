"""Frozen C4.U on R1 on PRMBench, Socratic and Hard2Verify, plus the PRISM / CROP (/ ARES / SLIDER) panel.
Pre-declared in PROTOCOL.md (revision 2, approved 2026-11-08, amendment 1). CPU, stored data, no inference.

Rows per cell: C4.U (frozen_c4u/c4u.py), C10 (lit_within method flip=True 'EQ'), AUTO+GAP, TELE16+GAP, PRM native,
PRM+GAP (better of two scales, chosen with labels on the evaluated answers).
Representation R1 everywhere: [zp, PRM error prob standardized over the cell, answer-z of the global rank->normal
(auto_raw_plus_z.rank_gauss) of the 16 raw N16 channels]. External raw channels: c4u_r1_external_inputs_v1.

  python run.py fixed [bench prm]        fixed fits, parity gates, protocols  -> FIXED.json, fixed/*.npz, PARITY.json
  python run.py refit [--B 1000] [--workers 12] [--cell bench prm]   refit bootstrap (Socratic, Hard2Verify)
                                                                       -> refit/*.npz (with --cell: smoke, no write)
  python run.py summarize                -> RESULTS.json (fixed + refit + PRMBench Step-513 refit), TABLES.md
"""
import os
import sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1' if 'refit' in sys.argv else '4')
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
import argparse
import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RR = HERE.parent
WT = RR.parents[1]
sys.path.insert(0, str(RR / 'review_after_stage4/papers_cmp'))
sys.path.insert(0, str(RR))
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


PC = _load('pc_compute', RR / 'review_after_stage4/papers_cmp/compute.py')      # protocol functions (unchanged)
RB = _load('rb_run', RR / 'refit_bootstrap/run.py')                              # Step-513 refit machinery
FU = _load('c4u_frozen', RR / 'frozen_c4u/c4u.py')                               # the frozen recipe
DATA = Path(os.environ['COLLECTION_DATA'])
AR = _load('arpz_bundle', DATA / 'auto_raw_plus_z_bundle/code/auto_raw_plus_z.py')  # rank_gauss, N16, DIG
L, C = RB.L, RB.C
E, S8, M, K, S1 = C.E, C.S8, C.M, C.K, C.S1
W = RB.W
CC = PC.CC
INP = DATA / 'c4u_r1_external_inputs_v1'
EXT_DIR = {'socratic': 'socratic', 'hard2verify': 'h2v'}
SUFFIX = re.compile(r'-(claude-sonnet-4|gemini-2\.5-pro|GPT-5)$')
ROWS = ['C4.U', 'C10', 'AUTO+GAP', 'TELE16+GAP', 'PRM native', 'PRM+GAP']
PRM_ROWS = ['PRM native', 'PRM+GAP']
CONTR = [('C4.U', b) for b in ROWS[1:]]
CELLS = [(b, p) for b in ('prmbench', 'socratic', 'hard2verify') for p in M.PRMS]
CROP_SEEDS_EXT = list(range(2806, 2906))
B_REFIT = 1000
FROZEN = json.loads((RR / 'frozen_c4u/FROZEN_C4U.json').read_text())
REF_PC = json.loads((RR / 'review_after_stage4/papers_cmp/out/RESULTS.json').read_text())
REF_RB = json.loads((RR / 'refit_bootstrap/RESULTS.json').read_text())
NR_ALL = {r['prm']: r for r in csv.DictReader(open(WT / 'results/neighbor_readout_v1/RESULTS.csv'))
          if r['benchmark'] == 'hard2verify' and r['readout'] == 'GAP' and r['stage'] == 'reference' and r['arm'] == 'TELE_N16'}
REF177 = {(r['model'], r['arm']): r for r in csv.DictReader(open(WT / 'results/prm_boost_collection_v1/refs/hard2verify_common_177_RESULTS.csv'))}
PAR = []


def gate(name, got, ref, tol=1e-6):
    assert abs(float(got) - float(ref)) < tol, f'PARITY FAIL {name}: {got} vs {ref}'
    PAR.append(dict(check=name, got=float(got), ref=float(ref), diff=float(abs(float(got) - float(ref)))))


def gate_true(name, ok, detail=''):
    assert ok, f'PARITY FAIL {name} {detail}'
    PAR.append(dict(check=name, got=1.0, ref=1.0, diff=0.0, detail=str(detail)))


def sha(*arrays):                                                              # = frozen_c4u/freeze.py:sha
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def ext(prm):
    return E.EXT_NAME.get(prm, prm)


# ------------------------------------------------------------------------------------------- R1 inputs
def rank16(V, names, act):
    """Global rank->normal of the 16 channels over all steps of the cell; digit channels over active steps only."""
    return np.column_stack([AR.rank_gauss(V[:, names.index(n)], act[:, AR.DIG.index(n)] if n in AR.DIG else None) for n in AR.N16])


def masked_az(x, off, mask=None):
    out = np.zeros(len(x))
    for a, b in zip(off[:-1], off[1:]):
        m = np.ones(b - a, bool) if mask is None else mask[a:b]; v = x[a:b][m]
        if len(v) and v.std() > 0:
            out[a:b][m] = (v - v.mean()) / v.std()
    return out


def gate_r1_builder_prmbench(prm, X):
    """Gate 8.3a: the builder on PRMBench's raw17 reproduces rr_common.build_R1's X."""
    B = np.load(C.BUNDLE / f'INPUTS_{prm}.npz', allow_pickle=False); off = B['offsets']
    names = [str(x) for x in B['raw17_names']]; dn = [str(x) for x in B['digit_names']]
    assert dn == AR.DIG and [str(x)[4:] for x in B['names34'][18:34]] == AR.N16
    G = np.column_stack([AR.rank_gauss(B['raw17'][:, names.index(n)], B['digit_active'][:, dn.index(n)] if n in AR.DIG else None) for n in AR.N16])
    gate(f'prmbench {prm} R1 builder rank->normal vs bundle X34', np.abs(G - B['X34'][:, 18:34]).max(), 0, 1e-12)
    Zr = np.column_stack([E.answer_z(G[:, j], off) for j in range(16)])
    gate(f'prmbench {prm} R1 builder channels vs build_R1', np.abs(Zr - X[:, 2:]).max(), 0, 1e-12)
    rawp = 1. - B['reward']
    gate_true(f'prmbench {prm} R1 builder column 1 exact', np.array_equal((rawp - rawp.mean()) / rawp.std(), X[:, 1]))


def external_inputs(bench, prm, c):
    """Load the received bank files, check them (gate 8.3b), return the R1 channel matrix in c's step order."""
    d = INP / bench / ext(prm)
    sums = {ln.split()[1]: ln.split()[0] for ln in (INP / 'C4U_R1_SHA256SUMS.txt').read_text().splitlines() if ln.strip()}
    for f in ('FEATURES.npz', 'REWARDS.npz'):
        gate_true(f'{bench} {prm} {f} sha256', hashlib.sha256((d / f).read_bytes()).hexdigest()
                  == sums[f'full_{ext(prm)}_{bench}/bank_v2/{f}'])
    F = np.load(d / 'FEATURES.npz', allow_pickle=False); R = np.load(d / 'REWARDS.npz', allow_pickle=False)
    S = np.load(DATA / EXT_DIR[bench] / f'SCORES_{ext(prm)}.npz', allow_pickle=False)
    CH = np.load(DATA / EXT_DIR[bench] / f'SCORES_{ext(prm)}_CHANNELS.npz', allow_pickle=False)
    uids, off = F['uids'].astype(str), F['offsets'].astype(np.int64)
    gate_true(f'{bench} {prm} layout', np.array_equal(uids, S['uids'].astype(str)) and np.array_equal(F['nonempty'], S['nonempty'])
              and np.array_equal(F['nonempty_lengths'], S['nonempty_lengths']) and np.array_equal(uids, CH['uids'].astype(str))
              and np.array_equal(off, CH['offsets']) and np.array_equal(R['uids'].astype(str), uids))
    names = [str(x) for x in F['names']]; V = F['values']; act = F['digit_active'].astype(bool)
    cn = [str(x) for x in CH['channel_names__N16']]; assert cn == AR.N16
    Zs = CH['channels__N16'].astype(float)
    dz = max(np.abs(masked_az(V[:, names.index(n)], off, act[:, AR.DIG.index(n)] if n in AR.DIG else None) - Zs[:, j]).max()
             for j, n in enumerate(AR.N16))
    gate(f'{bench} {prm} answer-z of received raw == stored channels__N16', dz, 0, 1e-6)
    gate(f'{bench} {prm} 1 - reward == stored PRMPROB', np.abs((1 - R['rewards'][F['nonempty']]) - S['score__PRMPROB']).max(), 0, 1e-6)
    G = rank16(V, names, act)
    pos = {u: j for j, u in enumerate(uids)}
    rows = np.concatenate([np.arange(off[pos[u]], off[pos[u] + 1]) for u in c.ids]); assert len(rows) == c.off[-1]
    return np.column_stack([E.answer_z(G[rows, j], c.off) for j in range(16)])


def problem_groups(ids):
    return np.array([SUFFIX.sub('', u) for u in ids])


def load_cell(bench, prm, gates=True):
    if bench == 'prmbench':
        c, ans_eval, X, ab, wk = W.load('prmbench', prm, 'R1')
        if gates:
            gate_r1_builder_prmbench(prm, X)
        return c, ans_eval, X, ab, wk
    c = E.load(bench, prm)
    if bench == 'socratic':
        c.groups = np.array([u.split(':')[-1] for u in c.ids]); _, ans_eval = K.eval_rows(c, 'socratic')
    else:
        gold = list(E.gold('hard2verify'))
        if gates:
            gate_true('hard2verify regex matches all gold uids', len(gold) == 200 and all(SUFFIX.search(u) for u in gold), len(gold))
            gate_true('hard2verify 80 problems', len(set(problem_groups(gold))) == 80, len(set(problem_groups(gold))))
        c.groups = problem_groups(c.ids); _, ans_eval = K.eval_rows(c, 'hard2verify')
        if gates:
            gate_true(f'hard2verify {prm} 177 eval answers / 79 problems',
                      ans_eval.sum() == 177 and len(set(c.groups[ans_eval])) == 79, (int(ans_eval.sum()), len(set(c.groups[ans_eval]))))
    Zr = external_inputs(bench, prm, c) if gates else external_inputs_nogate(bench, prm, c)
    zp = E.answer_z(c.arms[K.prm_arm(c)], c.off); raw = c.arms['PRMPROB']
    X = np.column_stack([zp, (raw - raw.mean()) / raw.std(), Zr])
    return c, ans_eval, X, {1: raw > .5}, c.keep


def external_inputs_nogate(bench, prm, c):
    F = np.load(INP / bench / ext(prm) / 'FEATURES.npz', allow_pickle=False)
    uids, off = F['uids'].astype(str), F['offsets'].astype(np.int64)
    G = rank16(F['values'], [str(x) for x in F['names']], F['digit_active'].astype(bool))
    pos = {u: j for j, u in enumerate(uids)}
    rows = np.concatenate([np.arange(off[pos[u]], off[pos[u] + 1]) for u in c.ids])
    return np.column_stack([E.answer_z(G[rows, j], c.off) for j in range(16)])


def subcell(c, ans_mask):
    """The cell restricted to some answers (fresh object: no cached z / flags). Identity when all answers are kept."""
    if ans_mask.all():
        return c
    n_ans, n_st = len(c.ids), c.off[-1]
    srow = np.repeat(ans_mask, np.diff(c.off)); s = E.Cell()
    for k, v in c.__dict__.items():
        if k.startswith('_'):
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n_st and k != 'off':
            v = v[srow]
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n_ans:
            v = v[ans_mask]
        elif k == 'arms':
            v = {a: x[srow] for a, x in v.items()}
        setattr(s, k, v)
    s.off = np.r_[0, np.cumsum(np.diff(c.off)[ans_mask])].astype(np.int64)
    e = c.empty; keep_e = ans_mask[e['answer']]; newid = np.cumsum(ans_mask) - 1
    s.empty = {k: (v[keep_e] if k != 'answer' else newid[v[keep_e]]) for k, v in e.items()}
    return s


# ------------------------------------------------------------------------------------------- fixed fits
def fit_rows(c, ans_eval, X, ab):
    r = FU.c4u(c, X, ab)
    l10 = L.method(c, X, ab, True, 'EQ')
    zp = E.answer_z(c.arms[K.prm_arm(c)], c.off)
    assert np.array_equal(zp, X[:, 0])
    s_auto, _ = S8.auto(E.channels(c, 'N16'), zp)
    pb = c.bench == 'prmbench'
    meth = {'C4.U': dict(score=r['rank'], F=r['flags'].astype(bool), native=False),
            'C10': dict(score=l10['rank'], F=l10['F0'].astype(bool), native=False),
            'AUTO+GAP': dict(score=s_auto, F=S8.gap_flags(c, s_auto), native=False),
            'TELE16+GAP': dict(score=c.arms['TELE_N16'], F=S8.gap_flags(c, c.arms['TELE_N16']), native=False),
            'PRM native': dict(score=(1. - c.extra['reward']) if pb else c.arms['PRMPROB'], F=c.native_flag.astype(bool), native=True)}
    bs = CC.best_scale(subcell(c, ans_eval))
    meth['PRM+GAP'] = dict(score=c.arms[bs], F=c.flags(bs, 'GAP').astype(bool), native=False, arm=bs)
    return meth, r


def stats(c, ans_eval, wk, d):
    wa = E.per_answer_auc(c.err, d['score'], c.off, wk); wa[~ans_eval] = np.nan
    return wa, E.counts_by_answer(c, d['F'], d['native']) * ans_eval[:, None]


def row_metrics(c, ans_eval, d, st):
    off = c.off; keep, err = c.keep.astype(bool), c.err.astype(bool); F = d['F']
    o = dict(S8.point(c, st)); o['official'] = o.pop('gap_prmscore')
    Cs = st[1].sum(0); rt = E.rates(Cs)
    o.update({k: rt[k] for k in ('TPR', 'TNR', 'FPR', 'FNR', 'Precision')})
    if c.bench != 'prmbench':
        o['prmscore_form'] = 100 * float(E.official_from_counts(Cs, 'socratic'))
    em = np.repeat(ans_eval, np.diff(off)) & keep
    o['pooled_auroc'] = float(roc_auc_score(err[em], d['score'][em]))
    kf = np.add.reduceat((F & keep).astype(int), off[:-1])[ans_eval]; tk = np.add.reduceat((err & keep).astype(int), off[:-1])[ans_eval]
    kall = np.add.reduceat(F.astype(int), off[:-1])[ans_eval]
    o.update(mean_flags=float(kf.mean()), flags_over_errors=float(kf.sum() / tk.sum()),
             zero_flag_answers=int((kall == 0).sum()), n_eval_answers=int(ans_eval.sum()))
    return o


def categories(c, F, Cm, native, key, m):
    if c.bench == 'prmbench':
        cats = E.category_scores(c, F); tot, cls = E.official(c, F, native)
        for short, cl in E.CATS:
            if cl != 'multi_solutions':
                gate(f'{key} {m} cat {short} official evaluator', cls[cl], cats[short], 1e-6)
        return cats, tot
    if c.bench == 'socratic':
        cat, acat = {}, np.asarray(c.cat)
        for ab_, suf, _ in PC.SOC_CATS:
            cat[ab_] = 100 * float(E.official_from_counts(Cm[acat == suf].sum(0), 'socratic'))
        for p in PC.PATTERNS:
            sufs = [s for a_, s, pp in PC.SOC_CATS if pp == p]
            cat[f'{p} (pooled)'] = 100 * float(E.official_from_counts(Cm[np.isin(acat, sufs)].sum(0), 'socratic'))
            cat[f'{p} (mean)'] = float(np.mean([cat[a_] for a_, s, pp in PC.SOC_CATS if pp == p]))
        return cat, None
    return {}, None


def cat_masks(c):
    if c.bench == 'prmbench':
        return {short: (np.asarray(c.cls) == cl) for short, cl in E.CATS}
    if c.bench == 'socratic':
        acat = np.asarray(c.cat); out = {a_: acat == s for a_, s, _ in PC.SOC_CATS}
        for p in PC.PATTERNS:
            out[f'{p} (pooled)'] = np.isin(acat, [s for a_, s, pp in PC.SOC_CATS if pp == p])
        return out
    return {}


def slider_rows(c, arms, flag_of):
    """PC.slider_rows with the flag lookup built from our rows (its LR readings unchanged; parity-checked)."""
    R = np.flatnonzero(c.cls == 'redundency'); sl = [slice(c.off[j], c.off[j + 1]) for j in R]; out = []
    keep = [np.arange(x.start, x.stop) for x in sl]; rows = np.concatenate(keep); y = c.err[rows].astype(bool)
    for arm in arms:
        s = c.arms[arm]; acc, bal = [], []
        for sd in range(10):
            perm = np.random.default_rng(sd).permutation(len(keep)); h = len(keep) // 2
            xh = np.concatenate([s[keep[k]] for k in perm[:h]])[:, None]; yh = np.concatenate([c.err[keep[k]] for k in perm[:h]])
            xt = np.concatenate([s[keep[k]] for k in perm[h:]])[:, None]; yt = np.concatenate([c.err[keep[k]] for k in perm[h:]])
            p = LogisticRegression(class_weight='balanced').fit(xh, yh).predict(xt).astype(bool)
            acc.append(100 * (p == yt).mean()); bal.append(50 * (p[yt].mean() + (~p[~yt]).mean()))
        f = flag_of[arm][rows]
        out.append(dict(arm=arm, acc_balanced_threshold=float(np.mean(acc)), bal_acc_LR=float(np.mean(bal)),
                        labelfree_acc=float(100 * (f == y).mean()), labelfree_bal_acc=float(50 * (f[y].mean() + (~f[~y]).mean())),
                        auroc=float(roc_auc_score(y, s[rows]))))
    return out


def prism_ext(c, arms):
    """PRISM matched-TPR, adapted (Socratic / Hard2Verify): same 701-point grid and 87.30 target; PRM on its own risk."""
    out = []
    for arm in arms:
        v = c.arms[arm] if arm in ('PRM', 'PRMPROB') else CC.thr_score(c, arm)
        ts = np.quantile(v[c.keep], np.linspace(0.6, 0.95, 701))
        best = min((abs(E.rates(CC._counts(c, v >= t, c.keep))['TPR'] - 87.30), t) for t in ts)[1]
        fm = v >= best; rm = E.rates(CC._counts(c, fm, c.keep)); Cm = E.counts_by_answer(c, fm)
        out.append(dict(arm=arm, matchedTPR_TPR=rm['TPR'], matchedTPR_FPR=rm['FPR'], official=100 * float(E.official(c, fm)[0]),
                        prmscore_form=100 * float(E.official_from_counts(Cm.sum(0), 'socratic')),
                        matched=bool(abs(rm['TPR'] - 87.30) <= 2)))
    return out


def crop_ext(c, arms, seeds):
    """CROP adapted: every evaluated answer; label = included erroneous step; first error = first such step."""
    sl = [slice(c.off[j], c.off[j + 1]) for j in range(len(c.ids))]
    labels = [(c.err[s] & c.keep[s]).astype(bool) for s in sl]; has_err = np.array([lb.any() for lb in labels])
    per = lambda v: [v[s] for s in sl]; fixed = np.linspace(0, 1, 101)
    res = {a: dict(kept=[], risk=[], auroc=[], met=[]) for a in arms}
    for seed in seeds:
        tr, ca, te = CC.split_traces(has_err, seed)
        rows_tr = np.concatenate([np.arange(sl[k].start, sl[k].stop) for k in tr]); yte = np.concatenate([labels[k] for k in te])
        for a in arms:
            if a == 'PRM_native':
                sc, grid = per(c.arms['PRMPROB']), fixed
            else:
                sc, grid = per(c.arms[a]), np.quantile(c.arms[a][rows_tr], np.linspace(0, 1, 201))
            res[a]['auroc'].append(roc_auc_score(yte, np.concatenate([sc[k] for k in te])) if 0 < yte.mean() < 1 else np.nan)
            lam, ok = CC.crop_lambda(sc, labels, ca, grid, .05); Mm, Tn, cont = CC.crop_eval(sc, labels, te, lam)
            res[a]['kept'].append(100 * float(np.mean(Mm / np.maximum(Tn, 1)))); res[a]['risk'].append(100 * float(cont.mean()))
            res[a]['met'].append(bool(ok))
    out = []
    for a, d in res.items():
        k = np.array(d['kept']); o = dict(arm=a, kept_alpha05=float(k.mean()), kept_sd=float(k.std(ddof=1)),
                                          risk_alpha05=float(np.mean(d['risk'])), auroc=float(np.nanmean(d['auroc'])),
                                          bound_met_share=float(np.mean(d['met'])), n_seeds=len(seeds))
        if a != 'C4U':
            dk = np.array(res['C4U']['kept']) - k
            o['C4U_minus_kept'] = dict(mean=float(dk.mean()), q025=float(np.quantile(dk, .025)), q975=float(np.quantile(dk, .975)),
                                       share_C4U_more=float((dk > 0).mean()), share_equal=float((dk == 0).mean()))
        out.append(o)
    return out


def fixed_cell(bench, prm):
    t0 = time.time(); key = f'{bench}|{prm}|R1'
    c, ans_eval, X, ab, wk = load_cell(bench, prm)
    meth, r = fit_rows(c, ans_eval, X, ab)
    stt = {m: stats(c, ans_eval, wk, d) for m, d in meth.items()}
    res = {}
    for m, d in meth.items():
        o = row_metrics(c, ans_eval, d, stt[m])
        o['cat'], tot = categories(c, d['F'], stt[m][1], d['native'], key, m)
        if tot is not None:
            gate(f'{key} {m} official evaluator total', tot, o['official'], 1e-6)
        res[m] = o
    res['PRM+GAP']['arm'] = meth['PRM+GAP']['arm']
    info = dict(K=int(len(r['groups'])), groups=[g.tolist() for g in r['groups']], weights=[np.round(w, 6).tolist() for w in r['weights']],
                c4_sign=r['c4_sign'].astype(int).tolist(), prevalence=float(r['prevalence']), anchor_group=int(r['anchor_group']),
                unassigned=int(r['unassigned']), input_sha256=sha(X, ab[1], c.off, ans_eval, np.zeros(0) if wk is None else wk),
                flags_sha256=sha(r['flags'].astype(np.uint8)), rank_sha256_exact=sha(r['rank']),
                n_answers_fit=int(len(c.ids)), n_answers_eval=int(ans_eval.sum()), n_groups_boot=int(len(np.unique(c.groups))))

    # ---- parity gates
    if bench == 'prmbench':
        fz = FROZEN['cells'][key]
        gate(f'{key} C4.U PRMScore vs FROZEN', res['C4.U']['official'], fz['prmscore'], 1e-9)
        gate(f'{key} C4.U within-AUC vs FROZEN', res['C4.U']['within_auc'], fz['within_auc'], 1e-9)
        gate_true(f'{key} C4.U flags sha vs FROZEN', info['flags_sha256'] == fz['flags_sha256'])
        gate_true(f'{key} C4.U input sha vs FROZEN', info['input_sha256'] == fz['input_sha256'])
        info['rank_sha_equals_frozen'] = info['rank_sha256_exact'] == fz['rank_sha256_exact']
        rp = REF_PC[key]['methods']
        for m in ROWS[1:]:
            gate(f'{key} {m} PRMScore vs papers_cmp', res[m]['official'], rp[m]['prmscore'], 1e-6)
            gate(f'{key} {m} within-AUC vs papers_cmp', res[m]['within_auc'], rp[m]['within_auc'], 1e-6)
            for k_, v in rp[m]['cat'].items():
                gate(f'{key} {m} cat {k_} vs papers_cmp', res[m]['cat'][k_], v, 1e-6)
    elif bench == 'socratic':
        rp = REF_PC[f'socratic|{prm}|R0']['methods']
        for m in ('AUTO+GAP', 'TELE16+GAP', 'PRM native', 'PRM+GAP'):
            gate(f'{key} {m} official vs papers_cmp (rep-free)', res[m]['official'], rp[m]['prmscore'], 1e-6)
            gate(f'{key} {m} within-AUC vs papers_cmp (rep-free)', res[m]['within_auc'], rp[m]['within_auc'], 1e-6)
            for k_, v in rp[m]['cat'].items():
                gate(f'{key} {m} cat {k_} vs papers_cmp', res[m]['cat'][k_], v, 1e-6)
        info['R0_record'] = dict(C4U_frozen=FROZEN['cells'][f'socratic|{prm}|R0']['prmscore'], C10_papers_cmp=rp['C10']['prmscore'])
    else:
        ref = S1.S8_REF[('hard2verify', prm)]
        gate(f'{key} AUTO+GAP official vs Stage 8', res['AUTO+GAP']['official'], ref['gap_prmscore'], 1e-6)
        gate(f'{key} AUTO+GAP within-AUC vs Stage 8', res['AUTO+GAP']['within_auc'], ref['within_auc'], 1e-6)
        # amendment 1: TELE16 vs neighbor_readout on that reference's own answer set (all scored); 177 within vs refs
        allm = np.ones(len(c.ids), bool)
        st_all = stats(c, allm, wk, meth['TELE16+GAP']); pa = S8.point(c, st_all)
        gate(f'{key} TELE16+GAP official (all scored) vs neighbor_readout', pa['gap_prmscore'], 100 * float(NR_ALL[prm]['official']), 1e-6)
        gate(f'{key} TELE16+GAP within-AUC (all scored) vs neighbor_readout', pa['within_auc'], float(NR_ALL[prm]['within_auc']), 1e-6)
        gate(f'{key} TELE16 within-AUC (177) vs refs TELE_N16_Q80', res['TELE16+GAP']['within_auc'], float(REF177[(ext(prm), 'TELE_N16_Q80')]['within_auc']), 1e-6)
        gate(f'{key} PRM native official (177) vs refs', res['PRM native']['official'] / 100, float(REF177[(ext(prm), 'PRM_native')]['official_metric']), 1e-6)
        gate(f'{key} PRM native within-AUC (177) vs refs', res['PRM native']['within_auc'], float(REF177[(ext(prm), 'PRM_native')]['within_auc']), 1e-6)
    if bench != 'prmbench':
        st_, _ = S8.fit(E.channels(c, 'N16'))
        gate(f'{key} TELE16 refit S8.fit(N16) vs stored TELE_N16', np.abs(st_ - c.arms['TELE_N16']).max(), 0, 1e-6)

    # ---- fixed-fit paired bootstrap (2000 draws), with categories
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    boots, amask = {}, cat_masks(c)
    for a, b in CONTR:
        o = S8.boot(c, stt[a], stt[b], Wa); cats = {}
        for k_, mk in amask.items():
            Ca, Cb = stt[a][1] * mk[:, None], stt[b][1] * mk[:, None]
            if bench == 'prmbench':
                cl = dict(E.CATS)[k_]; da = PC.prmb_cat(Wa @ Ca, cl) - PC.prmb_cat(Wa @ Cb, cl)
            else:
                da = 100 * (E.official_from_counts(Wa @ Ca, 'socratic') - E.official_from_counts(Wa @ Cb, 'socratic'))
            cats[k_] = dict(delta=float(da[0]), ci=[float(np.quantile(da[1:], .025)), float(np.quantile(da[1:], .975))])
        o['cat'] = cats; boots[f'{a} - {b}'] = o
        gate(f'{key} boot point {a} - {b}', o['official']['delta'], res[a]['official'] - res[b]['official'], 1e-6)

    # ---- PRM rows on the refit draw rows 0..B (no refit needed), for the refit contrasts
    prm_draws = {m: np.column_stack(RB.weighted(c, stt[m], Wa[:B_REFIT + 1])) for m in ROWS}

    # ---- paper protocols (labelled access)
    proto = {}
    c.arms['C4U'] = meth['C4.U']['score']; c.arms['C10'] = meth['C10']['score']; c.arms['AUTO'] = meth['AUTO+GAP']['score']
    bs = meth['PRM+GAP']['arm']
    if bench == 'prmbench':
        arms = ['PRM_native', 'C4U', 'C10', 'AUTO', 'TELE_N16']
        flag_of = {'C4U': meth['C4.U']['F'], 'C10': meth['C10']['F'], 'AUTO': meth['AUTO+GAP']['F'], 'TELE_N16': meth['TELE16+GAP']['F'], bs: meth['PRM+GAP']['F']}
        proto['ARES'] = PC.ares_rows(c, arms)
        proto['SLIDER'] = slider_rows(c, [bs, 'C4U', 'C10', 'AUTO', 'TELE_N16'], flag_of)
        proto['PRISM_matched'] = PC.prism_matched(c, [bs, 'C4U', 'C10', 'AUTO', 'TELE_N16'])
        proto['CROP'] = PC.crop_rows(c, arms)
        rp = REF_PC[key]['proto']
        for P_, rows_ in proto.items():
            ref = {r_['arm']: r_ for r_ in rp[P_]}
            for r_ in rows_:
                if r_['arm'] in ref:
                    for f_, v in r_.items():
                        if f_ != 'arm':
                            gate(f'{key} {P_} {r_["arm"]} {f_} vs papers_cmp', v, ref[r_['arm']][f_], 1e-6)
    else:
        cs = subcell(c, ans_eval)
        proto['PRISM_matched_adapted'] = prism_ext(cs, [bs, 'C4U', 'C10', 'AUTO', 'TELE_N16'])
        proto['CROP_adapted'] = crop_ext(cs, ['PRM_native', 'C4U', 'C10', 'AUTO', 'TELE_N16'], CROP_SEEDS_EXT)
    print(f'{key} {time.time() - t0:.0f}s', {m: round(v['official'], 2) for m, v in res.items()}, flush=True)
    arrays = dict(rank=meth['C4.U']['score'], flags=meth['C4.U']['F'], posterior=r['posterior'], k=r['k'], ans_eval=ans_eval,
                  **{f'prm_draws__{m}': v for m, v in prm_draws.items()})
    return dict(methods=res, boot=boots, proto=proto, info=info, sec=time.time() - t0), arrays


def freeze_check():
    t = time.time()
    p = subprocess.run([sys.executable, str(RR / 'frozen_c4u/freeze.py')], capture_output=True, text=True)
    gate_true('frozen_c4u/freeze.py check', p.returncode == 0, p.stdout[-300:] + p.stderr[-300:])
    print(f'freeze.py check PASS ({time.time() - t:.0f}s)', flush=True)


def cmd_fixed(argv):
    cells = [tuple(argv[:2])] if argv else CELLS
    freeze_check()
    out = {}
    (HERE / 'fixed').mkdir(exist_ok=True)
    for b, p in cells:
        out[f'{b}|{p}|R1'], arrays = fixed_cell(b, p)
        if not argv:
            np.savez_compressed(HERE / 'fixed' / f'{b}__{p}.npz', **arrays)
    print(f'parity checks passed: {len(PAR)}, max diff {max(x["diff"] for x in PAR):.2e}', flush=True)
    if not argv:
        (HERE / 'FIXED.json').write_text(json.dumps(out, indent=1, default=float))
        (HERE / 'PARITY.json').write_text(json.dumps(dict(n_checks=len(PAR), max_diff=max(x['diff'] for x in PAR), checks=PAR), indent=1))


# ------------------------------------------------------------------------------------------- refit bootstrap
def refit_task(args):
    bench, prm, rows = args
    t0 = time.time(); key = f'{bench}|{prm}|R1'
    c, ans_eval, X, ab, wk = load_cell(bench, prm, gates=False)
    Z16 = E.channels(c, 'N16'); Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    F_none = np.zeros(c.off[-1], bool)
    Cempty = E.counts_by_answer(c, F_none) - RB.step_counts(c.err.astype(bool), c.keep.astype(bool), F_none, c.off)
    nA = len(RB.ARMS)
    res = dict(rows=np.asarray(rows), auc=np.zeros((len(rows), nA)), prm=np.zeros((len(rows), nA)), K=np.zeros(len(rows), int),
               prev=np.zeros(len(rows)), c4_sign=[], zero_flag=np.zeros(len(rows)))
    iU = RB.ARMS.index('C4.U')
    for r_i, b in enumerate(rows):
        if b == 0:
            idx, off_b, rep = np.arange(c.off[-1]), c.off, np.arange(len(c.off) - 1)
        else:
            idx, off_b, rep = RB.resample_index(c.off, Wa[b].astype(int))
        out, d = RB.fit_arms(off_b, X[idx], {k: v[idx] for k, v in ab.items()}, Z16[idx])
        for j, a in enumerate(RB.ARMS):
            res['auc'][r_i, j], res['prm'][r_i, j] = RB.draw_stats(c, ans_eval, wk, idx, off_b, rep, Cempty, *out[a])
        res['K'][r_i] = d['K']; res['prev'][r_i] = d['prev'][RB.CARMS.index('C4.U')]; res['c4_sign'].append(d['c4_sign'])
        kall = np.add.reduceat(out['C4.U'][1].astype(int), off_b[:-1]); res['zero_flag'][r_i] = float(((kall == 0) & ans_eval[rep]).sum())
        if b == 0:                                                     # parity on the full sample
            fz = FU.c4u(c, X, ab); l10 = L.method(c, X, ab, True, 'EQ')
            assert np.array_equal(out['C4.U'][0], fz['rank']) and np.array_equal(out['C4.U'][1], fz['flags']), f'refit parity C4.U {key}'
            assert np.array_equal(out['C10.EQ'][0], l10['rank']) and np.array_equal(out['C10.EQ'][1], l10['F0']), f'refit parity C10 {key}'
    res['c4_sign'] = np.array(res['c4_sign'])
    res['sec'] = time.time() - t0
    return key, res


def cmd_refit(argv):
    ap = argparse.ArgumentParser(); ap.add_argument('--B', type=int, default=B_REFIT); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--chunks', type=int, default=8); ap.add_argument('--cell', nargs=2)
    a = ap.parse_args(argv)
    cells = [tuple(a.cell)] if a.cell else [(b, p) for b, p in CELLS if b != 'prmbench']
    rows = np.arange(a.B + 1); parts = np.array_split(rows, a.chunks if a.B >= a.chunks else 1)
    tasks = [(b, p, part.tolist()) for b, p in cells for part in parts]
    t0 = time.time(); got = {}
    results = map(refit_task, tasks) if a.workers == 1 else ProcessPoolExecutor(a.workers).map(refit_task, tasks)
    for key, res in results:
        got.setdefault(key, []).append(res)
        print(f'{key} rows {res["rows"][0]}-{res["rows"][-1]} {res["sec"]:.0f}s', flush=True)
    FX = json.loads((HERE / 'FIXED.json').read_text()) if (HERE / 'FIXED.json').exists() else None
    (HERE / 'refit').mkdir(exist_ok=True)
    for key, parts_ in got.items():
        parts_.sort(key=lambda r: r['rows'][0])
        R = {k: np.concatenate([p[k] for p in parts_]) for k in ('rows', 'auc', 'prm', 'K', 'prev', 'c4_sign', 'zero_flag')}
        assert np.array_equal(R['rows'], rows)
        if FX is not None:                                            # row 0 == the fixed fit (all arms we report)
            for arm, row in (('C4.U', 'C4.U'), ('C10.EQ', 'C10'), ('AUTO+GAP', 'AUTO+GAP'), ('TELE16+GAP', 'TELE16+GAP')):
                j = RB.ARMS.index(arm)
                gate(f'{key} refit row0 {row} official vs fixed', R['prm'][0, j], FX[key]['methods'][row]['official'], 1e-9)
                gate(f'{key} refit row0 {row} within vs fixed', R['auc'][0, j], FX[key]['methods'][row]['within_auc'], 1e-9)
        print(key, 'K full', R['K'][0], 'K same', float((R['K'][1:] == R['K'][0]).mean()), flush=True)
        if not a.cell:
            np.savez_compressed(HERE / 'refit' / (key.replace('|', '__') + '.npz'), arms=np.array(RB.ARMS), **R)
    print(f'refit done {time.time() - t0:.0f}s; parity checks {len(PAR)}', flush=True)
    if a.cell:
        print('smoke OK (nothing written)')


# ------------------------------------------------------------------------------------------- summary
def ci(d):
    return [float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))]


def refit_contrasts(key):
    """C4.U minus each row on refit draws 1..B. C-arms/AUTO/TELE16 refit; PRM rows on the same draw rows (no refit)."""
    b, p, _ = key.split('|')
    src = RR / 'refit_bootstrap/cells' / f'{b}__{p}__R1.npz' if b == 'prmbench' else HERE / 'refit' / (key.replace('|', '__') + '.npz')
    R = np.load(src, allow_pickle=False); arms = [str(x) for x in R['arms']]
    pd_ = np.load(HERE / 'fixed' / f'{b}__{p}.npz', allow_pickle=False)
    col = {'C4.U': 'C4.U', 'C10': 'C10.EQ', 'AUTO+GAP': 'AUTO+GAP', 'TELE16+GAP': 'TELE16+GAP'}
    B = len(R['rows']) - 1
    draws = {m: np.column_stack([R['prm'][:, arms.index(col[m])], R['auc'][:, arms.index(col[m])]]) for m in col}
    for m in PRM_ROWS:
        dm = pd_[f'prm_draws__{m}'][:B + 1]; draws[m] = np.column_stack([dm[:, 1], dm[:, 0]])
        assert np.array_equal(R['rows'], np.arange(B + 1))
    out = {}
    for a_, b_ in CONTR:
        o = out[f'{a_} - {b_}'] = {}
        for j, mname in ((0, 'official'), (1, 'auc')):
            d = draws[a_][:, j] - draws[b_][:, j]
            o[mname] = dict(point=float(d[0]), refit_ci=ci(d), sig_gain=bool(ci(d)[0] > 0), sig_loss=bool(ci(d)[1] < 0))
    if b != 'prmbench':                                                # row 0 of the saved refit == the fixed fit
        FX = json.loads((HERE / 'FIXED.json').read_text())[key]['methods']
        for m in col:
            gate(f'{key} refit row0 {m} official vs fixed (saved npz)', draws[m][0, 0], FX[m]['official'], 1e-9)
            gate(f'{key} refit row0 {m} within vs fixed (saved npz)', draws[m][0, 1], FX[m]['within_auc'], 1e-9)
    for m in PRM_ROWS:
        FX_ = json.loads((HERE / 'FIXED.json').read_text())[key]['methods'][m]
        gate(f'{key} PRM draws row0 {m} official vs fixed', draws[m][0, 0], FX_['official'], 1e-9)
    if b == 'prmbench':                                                # parity with Step 513's own summary
        S = REF_RB['summary'][f'prmbench|{p}|R1']['contrasts']
        for ref_name, ours in (('C4.U - C10.EQ', 'C4.U - C10'), ('C4.U - AUTO+GAP', 'C4.U - AUTO+GAP'), ('C4.U - TELE16+GAP', 'C4.U - TELE16+GAP')):
            gate(f'{key} refit {ours} point vs Step 513', out[ours]['official']['point'], S[ref_name]['prm']['point'], 1e-9)
            for i in (0, 1):
                gate(f'{key} refit {ours} CI vs Step 513', out[ours]['official']['refit_ci'][i], S[ref_name]['prm']['refit_ci'][i], 1e-9)
    stab = dict(B=int(B))
    if 'K' in R.files:
        stab.update(K_full=int(R['K'][0]), K_share_equal=float((R['K'][1:] == R['K'][0]).mean()))
    if 'zero_flag' in R.files:
        stab['zero_flag_answers_q'] = np.quantile(R['zero_flag'][1:], [.025, .5, .975]).tolist()
    return out, stab


def readings(res):
    def cnt(cells, contr, metric='official'):
        o = dict(above=0, includes0=0, below=0)
        for k in cells:
            r = res[k]['refit'][contr][metric]
            o['above' if r['sig_gain'] else 'below' if r['sig_loss'] else 'includes0'] += 1
        return o
    h2v = [k for k in res if k.startswith('hard2verify')]
    rd = {'1_transfer_h2v': {c_: cnt(h2v, c_) for c_ in ('C4.U - AUTO+GAP', 'C4.U - TELE16+GAP')},
          '2_vs_prm': {b: {c_: cnt([k for k in res if k.startswith(b)], c_) for c_ in ('C4.U - PRM+GAP', 'C4.U - PRM native')}
                       for b in ('prmbench', 'socratic', 'hard2verify')}}
    rd['2_vs_prm']['all12'] = {c_: cnt(list(res), c_) for c_ in ('C4.U - PRM+GAP', 'C4.U - PRM native')}
    return rd


def cmd_summarize(argv):
    FX = json.loads((HERE / 'FIXED.json').read_text())
    for k in FX:
        FX[k]['refit'], FX[k]['refit_stability'] = refit_contrasts(k)
    out = dict(protocol='PROTOCOL.md rev 2 + amendment 1 (approved 2026-11-08)', recipe_id=FU.RECIPE_ID,
               evidence_status='development: PRMBench and Socratic inspected repeatedly; Hard2Verify exposed (Research_Directions.md)',
               cells=FX, readings=readings(FX))
    (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))
    P = json.loads((HERE / 'PARITY.json').read_text()); P['checks'] += PAR; P['n_checks'] = len(P['checks'])
    P['max_diff'] = max(x['diff'] for x in P['checks']); (HERE / 'PARITY.json').write_text(json.dumps(P, indent=1))
    print('readings', json.dumps(out['readings'], indent=1))
    print(f'parity checks total {P["n_checks"]}, max diff {P["max_diff"]:.2e}')


if __name__ == '__main__':
    t0 = time.time()
    cmd = sys.argv[1]
    {'fixed': cmd_fixed, 'refit': cmd_refit, 'summarize': cmd_summarize}[cmd](sys.argv[2:])
    print(f'{time.time() - t0:.0f}s')
