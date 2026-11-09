"""GSP input variants on the frozen recipe C4.U (C4U-parisi-within-jaffe-cross-v1). CPU, stored data, no inference.

Only the input matrix X and the absolute-vote map `ab` change; everything else is the frozen function
frozen_c4u/c4u.py:c4u (called unchanged): L-SML partition anchored on column 0, GAP votes (absolute where `ab` says so),
C4 orientation, Parisi |u| within-group weights, Jaffe-2015 spectral cross-group fit, k = round(sum posterior) >= 0,
top-k flags. The variants are new recipe ids, not C4.U.

Arms (one cell = one PRM x one benchmark, fitted on its own answers, no labels):
  R1     = C4.U as frozen: [zp, p_std, answer-z(rank->normal(raw16))],             ab {1: p > .5}
  V1     = PRM once, raw:  [p_std, answer-z(rank->normal(raw16))],                  ab {0: p > .5}   (gsp-v1-prm-raw-once)
  V2     = raw telemetry:  [zp, p_std, std(raw16)],                                  ab {1: p > .5}   (gsp-v2-tele-raw)
  V1V2   = both:           [p_std, std(raw16)],                                      ab {0: p > .5}   (gsp-v1v2)
  V1g    = diagnostic only: V1 with the GAP vote on column 0 (the recipe's column-0 rule) instead of p > .5
p = 1 - reward (PRM error probability); p_std = (p - mean) / sd over all steps of the cell (one affine map).
std(raw16): each raw channel minus its mean, divided by its SD, over the cell's steps (one affine map per channel);
digit channels over their active steps, inactive steps set to 0 (the same neutral fill R1's rank->normal uses).
No rank->normal, no per-answer step.

  python run.py            -> RESULTS.json, PARITY.json (all 12 cells)
  python run.py bench prm  -> one cell, prints only (smoke)
  python run.py tables     -> TABLES.md from RESULTS.json
"""
import os
import sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '4')
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RR = HERE.parent


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


X_ = _load('c4u_ext_run', RR / 'c4u_external_v1/run.py')       # loaders, metrics, gates (unchanged)
FU, C, E, S8, AR = X_.FU, X_.C, X_.E, X_.S8, X_.AR
DATA = X_.DATA
FIXED = json.loads((RR / 'c4u_external_v1/FIXED.json').read_text())
OCT22 = json.loads((RR / 'email_2026-11-08/NUMBERS.json').read_text())['section2_prmbench']
CELLS = X_.CELLS
ARMS = ['R1', 'V1', 'V2', 'V1V2', 'V1g']
IDS = {'R1': FU.RECIPE_ID, 'V1': 'gsp-v1-prm-raw-once', 'V2': 'gsp-v2-tele-raw', 'V1V2': 'gsp-v1v2-prm-raw-once-tele-raw',
       'V1g': 'diag-v1-gapvote-col0'}
PAR = []


def gate(name, got, ref, tol):
    d = abs(float(got) - float(ref))
    PAR.append(dict(check=name, got=float(got), ref=float(ref), diff=d, tol=tol, ok=bool(d < tol)))
    assert d < tol, f'PARITY FAIL {name}: {got} vs {ref}'


def std_raw16(V, act):
    """V: n x 16 raw channels in AR.N16 order; act: n x 3 digit-active mask (AR.DIG order)."""
    out = np.zeros(V.shape)
    for j, n in enumerate(AR.N16):
        m = act[:, AR.DIG.index(n)] if n in AR.DIG else np.ones(len(V), bool)
        m = m & np.isfinite(V[:, j])
        x = V[m, j]; out[m, j] = (x - x.mean()) / x.std()
    return out


def raw_inputs(bench, prm, c):
    """Return (p, raw16 in AR.N16 order, digit-active n x 3) in c's step order."""
    if bench == 'prmbench':
        B = np.load(C.BUNDLE / f'INPUTS_{prm}.npz', allow_pickle=False)
        assert np.array_equal(B['offsets'], c.off)
        names = [str(x) for x in B['raw17_names']]; dn = [str(x) for x in B['digit_names']]; assert dn == AR.DIG
        V = np.column_stack([B['raw17'][:, names.index(n)] for n in AR.N16]).astype(float)
        A = np.load(C.A18.RC.DATA / f'ABL5_SCORES_{prm}.npz'); assert np.array_equal(A['offsets'], c.off)
        return 1. - A['reward'], V, B['digit_active'].astype(bool)
    F = np.load(X_.INP / bench / X_.ext(prm) / 'FEATURES.npz', allow_pickle=False)
    uids, off = F['uids'].astype(str), F['offsets'].astype(np.int64)
    names = [str(x) for x in F['names']]
    pos = {u: j for j, u in enumerate(uids)}
    rows = np.concatenate([np.arange(off[pos[u]], off[pos[u] + 1]) for u in c.ids]); assert len(rows) == c.off[-1]
    V = np.column_stack([F['values'][rows, names.index(n)] for n in AR.N16]).astype(float)
    return c.arms['PRMPROB'].astype(float), V, F['digit_active'].astype(bool)[rows]


def build(bench, prm, c, X):
    p, V, act = raw_inputs(bench, prm, c)
    pstd = (p - p.mean()) / p.std()
    # the R1 matrix's columns 1.. must be exactly p_std and the rank->normal answer-z of these same raw channels
    gate(f'{bench}|{prm} R1 col1 == p_std', np.abs(X[:, 1] - pstd).max(), 0, 1e-12)
    G = np.column_stack([AR.rank_gauss(V[:, j], act[:, AR.DIG.index(n)] if n in AR.DIG else None) for j, n in enumerate(AR.N16)])
    Zr = np.column_stack([E.answer_z(G[:, j], c.off) for j in range(16)])
    gate(f'{bench}|{prm} R1 cols 2-17 == answer-z(rank->normal(raw16))', np.abs(Zr - X[:, 2:]).max(), 0, 1e-9)
    R16 = std_raw16(V, act)
    zp = X[:, 0]; tele = X[:, 2:]
    absr = p > .5
    return {'R1': (X, {1: absr}),
            'V1': (np.column_stack([pstd, tele]), {0: absr}),
            'V2': (np.column_stack([zp, pstd, R16]), {1: absr}),
            'V1V2': (np.column_stack([pstd, R16]), {0: absr}),
            'V1g': (np.column_stack([pstd, tele]), {})}, dict(raw16_nonfinite=int((~np.isfinite(V)).sum()),
                                                            digit_inactive=int((~act).sum()))


def colnames(arm):
    tele = list(AR.N16)
    return (['zp', 'p'] if arm in ('R1', 'V2') else ['p']) + tele


def count_metrics(c, ans_eval, F, r):
    """Counts over the steps the benchmark labels (keep) of the evaluated answers."""
    keep, err, off = c.keep.astype(bool), c.err.astype(bool), c.off
    nlab = np.add.reduceat(keep.astype(int), off[:-1]); nlab[np.diff(off) == 0] = 0
    kf = np.add.reduceat((F & keep).astype(int), off[:-1]); kf[np.diff(off) == 0] = 0
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); tk[np.diff(off) == 0] = 0
    a = ans_eval & (nlab > 0)
    em = np.repeat(ans_eval, np.diff(off)) & keep
    o = dict(n_answers=int(a.sum()), n_labeled_steps=int(nlab[a].sum()),
             mean_flags=float(kf[a].mean()), mean_true_errors=float(tk[a].mean()),
             no_flag_share=float((kf[a] == 0).mean()), true_error_free_share=float((tk[a] == 0).mean()),
             true_step_error_rate=float(err[em].mean()), flag_rate=float(F[em].mean()))
    if r is not None:
        o.update(est_prevalence=float(r['prevalence']), mean_posterior_labeled=float(r['posterior'][em].mean()))
    return o


def run_cell(bench, prm):
    t0 = time.time(); key = f'{bench}|{prm}|R1'
    c, ans_eval, X, ab, wk = X_.load_cell(bench, prm, gates=True)
    arms, inp = build(bench, prm, c, X)
    out = dict(arms={}, inputs=inp, failures={})
    st, fl = {}, {}
    for arm in ARMS:
        Xa, aba = arms[arm]
        try:
            r = FU.c4u(c, Xa, aba)
        except FU.RecipeFailure as ex:
            out['failures'][arm] = str(ex); out['arms'][arm] = dict(recipe_id=IDS[arm], failure=str(ex)); continue
        names = colnames(arm)
        grp = [[names[j] for j in g] for g in r['groups']]
        info = dict(recipe_id=IDS[arm], K=len(r['groups']), groups=grp, anchor_group=int(r['anchor_group']),
                    anchor_group_members=grp[r['anchor_group']], unassigned=int(r['unassigned']),
                    weights=[np.round(w, 4).tolist() for w in r['weights']], c4_sign=r['c4_sign'].astype(int).tolist(),
                    prevalence=float(r['prevalence']), psi=np.round(r['psi'], 4).tolist(), eta=np.round(r['eta'], 4).tolist())
        if arm in ('R1', 'V2'):
            info['p_col_group'] = next(i for i, g in enumerate(r['groups']) if 1 in g) if any(1 in g for g in r['groups']) else None
        rows = {}
        for rule, F in (('own', r['flags'].astype(bool)), ('gap', S8.gap_flags(c, r['rank']))):
            d = dict(score=r['rank'], F=F, native=False)
            s_ = X_.stats(c, ans_eval, wk, d)
            m = X_.row_metrics(c, ans_eval, d, s_)
            rows[rule] = dict(official=m['official'], within_auc=m['within_auc'], TPR=m['TPR'], TNR=m['TNR'],
                              **count_metrics(c, ans_eval, F, r if rule == 'own' else None))
            st[(arm, rule)] = s_; fl[(arm, rule)] = F
        info['own'], info['gap'] = rows['own'], rows['gap']
        if arm == 'R1':
            info['flags_sha256'] = X_.sha(r['flags'].astype(np.uint8))
        out['arms'][arm] = info
    # ---- parity: R1 == frozen C4.U in FIXED.json
    fx = FIXED[key]['methods']['C4.U']
    gate(f'{key} R1 official vs FIXED C4.U', out['arms']['R1']['own']['official'], fx['official'], 1e-9)
    gate(f'{key} R1 within-AUC vs FIXED C4.U', out['arms']['R1']['own']['within_auc'], fx['within_auc'], 1e-9)
    gate(f'{key} R1 flags sha vs FIXED C4.U', float(out['arms']['R1']['flags_sha256'] == FIXED[key]['info']['flags_sha256']), 1., .5)
    gate(f'{key} R1 prevalence vs FIXED C4.U', out['arms']['R1']['prevalence'], FIXED[key]['info']['prevalence'], 1e-9)
    # ---- references
    ref = {}
    for m in ('PRM+GAP', 'PRM native', 'AUTO+GAP'):
        ref[m] = dict(official=FIXED[key]['methods'][m]['official'], within_auc=FIXED[key]['methods'][m]['within_auc'],
                      source=f'c4u_external_v1/FIXED.json {key} {m}')
    if bench == 'prmbench':
        o = OCT22[prm]['CHAIN']
        ref['Oct22 fusion (CHAIN_N16+GAP)'] = dict(official=o['GAP'], within_auc=o['within_auc'],
                                                   source=f'email_2026-11-08/NUMBERS.json section2_prmbench {prm} CHAIN')
    # PRM+GAP count metrics (same flags as FIXED's PRM+GAP row: c.flags(best_scale, 'GAP'))
    bs = X_.CC.best_scale(X_.subcell(c, ans_eval)); Fp = c.flags(bs, 'GAP').astype(bool)
    dP = dict(score=c.arms[bs], F=Fp, native=False); sP = X_.stats(c, ans_eval, wk, dP)
    gate(f'{key} PRM+GAP official vs FIXED', X_.row_metrics(c, ans_eval, dP, sP)['official'], ref['PRM+GAP']['official'], 1e-9)
    ref['PRM+GAP'].update(count_metrics(c, ans_eval, Fp, None)); ref['PRM+GAP']['arm'] = bs
    out['references'] = ref
    # ---- paired bootstrap (fits held fixed; source-group resampling, E.boot_weights as in c4u_external_v1)
    Wb, inv, ng = E.boot_weights(c); Wa = Wb[:, inv]
    out['n_boot_groups'] = int(ng); out['n_boot_draws'] = int(Wb.shape[0] - 1)
    boots = {}
    for arm in ARMS[1:]:
        for rule in ('own', 'gap'):
            if (arm, rule) in st:
                b = S8.boot(c, st[(arm, rule)], st[('R1', 'own' if rule == 'own' else 'gap')], Wa)
                boots[f'{arm}.{rule} - R1.{rule}'] = b
                gate(f'{key} boot point {arm}.{rule}', b['official']['delta'],
                     out['arms'][arm][rule]['official'] - out['arms']['R1'][rule]['official'], 1e-6)
    sP_ = sP
    for arm in ARMS:
        if (arm, 'own') in st:
            boots[f'{arm}.own - PRM+GAP'] = S8.boot(c, st[(arm, 'own')], sP_, Wa)
    out['boot'] = boots
    out['sec'] = time.time() - t0
    return out


def main(argv):
    cells = [tuple(argv[:2])] if argv else CELLS
    res = {}
    for b, p in cells:
        k = f'{b}|{p}'
        res[k] = run_cell(b, p)
        a = res[k]['arms']
        print(k, f"{res[k]['sec']:.0f}s", 'failures', res[k]['failures'], flush=True)
        for arm in ARMS:
            if 'failure' in a[arm]:
                print(f'   {arm:5s} FAIL {a[arm]["failure"]}'); continue
            o, g = a[arm]['own'], a[arm]['gap']
            bo = res[k]['boot'].get(f'{arm}.own - R1.own')
            ci = '' if bo is None else f" d {bo['official']['delta']:+.2f}{np.round(bo['official']['ci'], 2).tolist()} dAUC {bo['auc']['delta']:+.4f}{np.round(bo['auc']['ci'], 4).tolist()}"
            print(f"   {arm:5s} K {a[arm]['K']} anchor {a[arm]['anchor_group_members']} | own {o['official']:.2f} gap {g['official']:.2f} "
                  f"wAUC {o['within_auc']:.4f} flags {o['mean_flags']:.2f}/{o['mean_true_errors']:.2f} "
                  f"noflag {o['no_flag_share']:.3f}/{o['true_error_free_share']:.3f} prev {o['est_prevalence']:.3f}/{o['true_step_error_rate']:.3f}{ci}",
                  flush=True)
    n_ok = sum(x['ok'] for x in PAR)
    print(f'parity checks {len(PAR)}, all ok {n_ok == len(PAR)}, max diff {max(x["diff"] for x in PAR):.2e}')
    if not argv:
        (HERE / 'RESULTS.json').write_text(json.dumps(dict(
            note='Development data (PRMBench/Socratic inspected repeatedly; Hard2Verify exposed). Variants are new recipe ids, '
                 'not C4.U. Fits label-free per cell; labels only score. Bootstrap: fits fixed, source groups resampled.',
            recipe_ids=IDS, cells=res), indent=1, default=float))
        (HERE / 'PARITY.json').write_text(json.dumps(dict(n_checks=len(PAR), all_ok=bool(n_ok == len(PAR)),
                                                          max_diff=max(x['diff'] for x in PAR), checks=PAR), indent=1))


if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[1:2] == ['tables']:
        _load('gsp_tables', HERE / 'tables.py').main()
    else:
        main(sys.argv[1:])
    print(f'{time.time() - t0:.0f}s')
