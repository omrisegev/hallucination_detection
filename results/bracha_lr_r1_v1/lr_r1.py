"""Supervised LR on the GSP inputs (R1) versus the frozen label-free GSP (C4.U), in-domain, on the SAME splits as
results/supervised_budget_v1/budget.py. CPU only, stored scores, no inference.

The old in-domain comparison (supervised_budget_v1) fitted LR on R0 = [PRM answer-z, 16 answer-z channels] (17 cols)
and compared it with AUTO. GSP now uses R1 (18 cols). This script:
  1. reproduces budget.py's 20 splits, its LR (StandardScaler + LR C=1 balanced) on R0 and its PRM arm, per rep, and
     gates them against BUDGET.csv (< 1e-6) at k=50 and k=all;
  2. fits the same LR on R1 (same splits, same labelled answers);
  3. scores PRM alone, the Oct 22 fusion (CHAIN_N16 + GAP), GSP (own count, and rank + GAP) on the same test half;
  4. reports official metric, within-answer AUC, TPR and FPR with c4u_external_v1/run.py stats + row_metrics.

  python lr_r1.py cell <bench> <prm>    -> cells/<bench>__<prm>.json (parity gates asserted)
  python lr_r1.py all [--workers 4]     -> every cell, then summarize
  python lr_r1.py summarize             -> RESULTS.json, TABLES.md
"""
import os
import sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '2')
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
import csv
import importlib.util
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


RUN = _load('c4u_ext_run', RES / 'rigorous_recipe_v1/c4u_external_v1/run.py')   # load_cell, stats, row_metrics, FU
BUD = _load('sup_budget', RES / 'supervised_budget_v1/budget.py')              # splits, lr(), point(), Cell (S1)
E, FU = RUN.E, RUN.FU
S8 = BUD.S8                                                                     # budget.py's GAP readout
FIXED = json.loads((RES / 'rigorous_recipe_v1/c4u_external_v1/FIXED.json').read_text())
BENCHES = ['prmbench', 'socratic']
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
BUDGETS = [50, 'all']
REPS, SEED = BUD.REPS, BUD.SEED
METRICS = ['official', 'within_auc', 'TPR', 'FPR', 'TNR', 'FNR', 'Precision', 'pooled_auroc', 'mean_flags',
           'flags_over_errors', 'zero_flag_answers', 'n_eval_answers']
REF_ARMS = ['PRM+GAP', 'CHAIN+GAP', 'GSP own count', 'GSP rank+GAP']
LR_ARMS = ['LR-R0 GAP', 'LR-R0 p>.5', 'LR-R1 GAP', 'LR-R1 p>.5']


def gate(par, name, got, ref, tol):
    d = abs(float(got) - float(ref))
    par.append(dict(check=name, got=float(got), ref=float(ref), diff=d))
    assert d < tol, f'PARITY FAIL {name}: {got} vs {ref} (diff {d:.3e})'


def budget_rows(bench, prm):
    out = {}
    for r in csv.DictReader(open(RES / 'supervised_budget_v1/BUDGET.csv')):
        if r['bench'] == bench and r['prm'] == prm and r['k'] in ('50', 'all'):
            out[(int(r['rep']), 50 if r['k'] == '50' else 'all')] = r
    return out


def metrics(c, mask, wk, d):
    st = RUN.stats(c, mask, wk, d)
    o = RUN.row_metrics(c, mask, d, st)
    return {k: float(o[k]) for k in METRICS}


def run_cell(bench, prm):
    t0 = time.time(); par = []
    c, ans_eval, X, ab, wk = RUN.load_cell(bench, prm, gates=False)
    off = c.off; n_ans = len(c.ids)
    zp = E.answer_z(c.arms[BUD.K.prm_arm(c)], off)
    assert np.array_equal(zp, X[:, 0]), 'col0 of R1 is not the PRM answer-z'
    Z = E.channels(c, 'N16')
    R0_task = np.column_stack([X[:, 0], Z])
    R1 = X

    # ---- budget.py's own cell (S1.Cell): assert same answers / steps / labels and take ITS R0 matrix
    bc = BUD.S1.Cell(bench, prm)
    assert list(bc.c.ids) == list(c.ids) and np.array_equal(bc.c.off, off), 'answer order differs from budget.py'
    assert np.array_equal(bc.c.err.astype(int), c.err.astype(int)) and np.array_equal(bc.c.keep, c.keep)
    assert np.array_equal(bc.zp, zp)
    R0 = bc.X['Z16']
    r0_diff = float(np.abs(R0 - R0_task).max())          # answer_z re-applied to already answer-z channels
    par.append(dict(check=f'{bench} {prm} R0 (budget.py Z16) vs [X0, E.channels N16] max abs diff (info)',
                    got=r0_diff, ref=0.0, diff=r0_diff))
    # Not asserted: on PRMBench the three digit channels are stored as answer-z over ACTIVE steps (inactive = 0);
    # budget.py re-applies answer_z over all steps, which moves those columns (max ~0.42 on ~0.1% of steps).
    # The LR-R0 arm uses budget.py's own matrix, so that it reproduces BUDGET.csv exactly.
    r0_col_diff = np.abs(R0 - R0_task).max(0).tolist()
    ga = BUD.problem_groups(bc); ng = ga.max() + 1
    ga_run = np.unique(np.asarray(c.groups), return_inverse=True)[1]
    assert np.array_equal(ga, ga_run), 'problem groups differ between budget.py and run.py loaders'
    y = bc.y; train = bc.train; step_ans = bc.ans_of_step
    labelable = c.keep[off[:-1]].astype(bool) if bench == 'prmbench' else np.ones(n_ans, bool)
    del bc

    # ---- reference fits (label-free, whole cell)
    r = FU.c4u(c, X, ab)
    gsp_own = dict(score=r['rank'], F=r['flags'].astype(bool), native=False)
    gsp_gap = dict(score=r['rank'], F=S8.gap_flags(c, r['rank']).astype(bool), native=False)
    prm_gap = dict(score=zp, F=S8.gap_flags(c, zp).astype(bool), native=False)
    ref = {'PRM+GAP': prm_gap, 'GSP own count': gsp_own, 'GSP rank+GAP': gsp_gap}
    if 'CHAIN_N16' in c.arms:
        ref['CHAIN+GAP'] = dict(score=c.arms['CHAIN_N16'], F=S8.gap_flags(c, c.arms['CHAIN_N16']).astype(bool), native=False)

    # sanity gate: GSP own count on all eval answers == FIXED.json C4.U
    fx = FIXED['cells'] if 'cells' in FIXED else FIXED
    fz = fx[f'{bench}|{prm}|R1']['methods']['C4.U']
    m_all = metrics(c, ans_eval, wk, gsp_own)
    for k in ('official', 'within_auc', 'TPR', 'FPR'):
        gate(par, f'{bench} {prm} GSP own count (all answers) {k} vs FIXED.json C4.U', m_all[k], fz[k], 1e-9)
    if 'CHAIN+GAP' in ref:
        pass
    par.append(dict(check=f'{bench} {prm} R0 per-column max abs diff budget.py vs task definition (info)',
                    got=float(max(r0_col_diff)), ref=0.0, diff=float(max(r0_col_diff)), per_col=r0_col_diff))

    BR = budget_rows(bench, prm)
    reps = []
    for rep in range(REPS):
        rng = np.random.default_rng(SEED + rep)
        test_g = rng.permutation(ng)[: ng // 2]
        test = np.isin(ga, test_g); pool = np.flatnonzero(~test & labelable)
        order = rng.permutation(pool)
        mask = ans_eval & test
        rr = dict(rep=rep, n_test_answers=int(mask.sum()), ref={a: metrics(c, mask, wk, d) for a, d in ref.items()}, lr={})
        # parity: PRM column of BUDGET.csv (budget.py's own point())
        pb = BUD.point(type('X', (), dict(c=c))(), zp, test)
        b0 = BR[(rep, 50)]
        gate(par, f'{bench} {prm} rep{rep} PRM gap_prmscore vs BUDGET.csv', pb['gap_prmscore'], float(b0['PRM_gap_prmscore']), 1e-6)
        gate(par, f'{bench} {prm} rep{rep} PRM within_auc vs BUDGET.csv', pb['within_auc'], float(b0['PRM_within_auc']), 1e-6)
        gate(par, f'{bench} {prm} rep{rep} PRM official (row_metrics) == budget point', rr['ref']['PRM+GAP']['official'], pb['gap_prmscore'], 1e-9)
        for k in BUDGETS:
            n = len(order) if k == 'all' else k
            ans = order[:n]; tr = np.isin(step_ans, ans) & train
            b = BR[(rep, k)]
            assert int(b['n_answers']) == n and int(b['n_steps']) == int(tr.sum()), (rep, k, b['n_answers'], n, b['n_steps'], int(tr.sum()))
            assert len(np.unique(y[tr])) == 2
            out = dict(n_answers=int(n), n_steps=int(tr.sum()))
            for name, M in (('R0', R0), ('R1', R1)):
                mdl = BUD.lr(M[tr], y[tr])
                s = mdl.decision_function(M)
                p = mdl.predict_proba(M)[:, list(mdl.classes_).index(1)]
                d_gap = dict(score=s, F=S8.gap_flags(c, s).astype(bool), native=False)
                d_thr = dict(score=s, F=(p > .5), native=False)
                out[f'LR-{name} GAP'] = metrics(c, mask, wk, d_gap)
                out[f'LR-{name} p>.5'] = metrics(c, mask, wk, d_thr)
                if name == 'R0':
                    pt = BUD.point(type('X', (), dict(c=c))(), s, test)
                    gate(par, f'{bench} {prm} rep{rep} k={k} LR17 gap_prmscore vs BUDGET.csv', pt['gap_prmscore'], float(b['LR17_gap_prmscore']), 1e-6)
                    gate(par, f'{bench} {prm} rep{rep} k={k} LR17 within_auc vs BUDGET.csv', pt['within_auc'], float(b['LR17_within_auc']), 1e-6)
                    gate(par, f'{bench} {prm} rep{rep} k={k} LR-R0 official (row_metrics) == budget point', out['LR-R0 GAP']['official'], pt['gap_prmscore'], 1e-9)
                    gate(par, f'{bench} {prm} rep{rep} k={k} LR-R0 within (row_metrics) == budget point', out['LR-R0 GAP']['within_auc'], pt['within_auc'], 1e-9)
                out[f'coef_{name}'] = [float(v) for v in mdl[-1].coef_[0]]
            rr['lr'][str(k)] = out
        reps.append(rr)
        print(bench, prm, 'rep', rep, 'k=all LR-R1 GAP', round(rr['lr']['all']['LR-R1 GAP']['official'], 2),
              'GSP own', round(rr['ref']['GSP own count']['official'], 2), f'{time.time() - t0:.0f}s', flush=True)
    res = dict(bench=bench, prm=prm, n_answers=n_ans, n_eval=int(ans_eval.sum()), n_groups=int(ng),
               has_chain=('CHAIN+GAP' in ref), gsp_all_answers=m_all, gsp_K=int(len(r['groups'])),
               parity=dict(n=len(par), max_diff_gated=max(p['diff'] for p in par if 'info' not in p['check']), checks=par),
               reps=reps, sec=time.time() - t0)
    (HERE / 'cells').mkdir(exist_ok=True)
    (HERE / 'cells' / f'{bench}__{prm}.json').write_text(json.dumps(res, indent=1))
    print(f'{bench} {prm} done {res["sec"]:.0f}s, parity checks {len(par)}', flush=True)
    return bench, prm, res['sec']


def _task(a):
    return run_cell(*a)


def summarize():
    out = dict(design='budget.py splits (seed 20261101+rep, problem groups 50/50, labelled pool / test half), '
                      'LR = StandardScaler + LogisticRegression(C=1, balanced), budgets k=50 and all; metrics on test half',
               cells={}, parity={})
    lines = ['# LR on R1 vs GSP, in-domain, same splits as supervised_budget_v1 (mean over 20 reps, test half)', '',
             'official = PRMScore (PRMBench) / Socratic official, in points; TPR/FPR with positive = a VALID step (PRISM convention), in %.', '']
    npar, maxd = 0, 0.
    for bench in BENCHES:
        for prm in PRMS:
            f = HERE / 'cells' / f'{bench}__{prm}.json'
            if not f.exists():
                continue
            R = json.loads(f.read_text()); reps = R['reps']
            npar += R['parity']['n']; maxd = max(maxd, R['parity']['max_diff_gated'])
            cell = dict(n_answers=R['n_answers'], n_groups=R['n_groups'], gsp_all_answers=R['gsp_all_answers'],
                        gsp_K=R['gsp_K'], sec=R['sec'], arms={})
            arms = [a for a in REF_ARMS if a in reps[0]['ref']]
            for a in arms:
                per = {m: [rr['ref'][a][m] for rr in reps] for m in METRICS}
                cell['arms'][a] = {'reference (budget-independent)': dict(mean={m: float(np.mean(v)) for m, v in per.items()}, per_rep=per)}
            for a in LR_ARMS:
                cell['arms'][a] = {}
                for k in BUDGETS:
                    per = {m: [rr['lr'][str(k)][a][m] for rr in reps] for m in METRICS}
                    d = dict(mean={m: float(np.mean(v)) for m, v in per.items()}, per_rep=per, wins={})
                    for g in ('GSP own count', 'GSP rank+GAP'):
                        for m in ('official', 'within_auc'):
                            diff = np.array(per[m]) - np.array([rr['ref'][g][m] for rr in reps])
                            d['wins'][f'vs {g}: {m}'] = dict(lr_better=int((diff > 0).sum()), tie=int((diff == 0).sum()),
                                                              mean_diff=float(diff.mean()))
                    d['n_answers_labelled_mean'] = float(np.mean([rr['lr'][str(k)]['n_answers'] for rr in reps]))
                    d['n_steps_labelled_mean'] = float(np.mean([rr['lr'][str(k)]['n_steps'] for rr in reps]))
                    cell['arms'][a][str(k)] = d
            out['cells'][f'{bench}|{prm}'] = cell
            lines += [f'## {bench} / {prm}', '',
                      f'{R["n_answers"]} answers, {R["n_groups"]} problem groups; test half ~{int(np.mean([rr["n_test_answers"] for rr in reps]))} answers.',
                      '', '| arm | budget | official | within-AUC | TPR | FPR | LR>GSP own (off/AUC) | LR>GSP rank+GAP (off/AUC) |',
                      '|---|---|---|---|---|---|---|---|']
            for a in arms:
                mn = cell['arms'][a]['reference (budget-independent)']['mean']
                lines.append(f'| {a} | - | {mn["official"]:.2f} | {mn["within_auc"]:.4f} | {mn["TPR"]:.2f} | {mn["FPR"]:.2f} | | |')
            for k in BUDGETS:
                for a in LR_ARMS:
                    d = cell['arms'][a][str(k)]; mn = d['mean']; w = d['wins']
                    lines.append(f'| {a} | {k} | {mn["official"]:.2f} | {mn["within_auc"]:.4f} | {mn["TPR"]:.2f} | {mn["FPR"]:.2f} | '
                                 f'{w["vs GSP own count: official"]["lr_better"]}/{w["vs GSP own count: within_auc"]["lr_better"]} | '
                                 f'{w["vs GSP rank+GAP: official"]["lr_better"]}/{w["vs GSP rank+GAP: within_auc"]["lr_better"]} |')
            lines.append('')
    out['parity'] = dict(n_checks=npar, max_diff_gated=maxd)
    (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1))
    (HERE / 'TABLES.md').write_text('\n'.join(lines) + '\n')
    print('parity checks', npar, 'max diff', maxd)


if __name__ == '__main__':
    t0 = time.time(); cmd = sys.argv[1]
    if cmd == 'cell':
        run_cell(sys.argv[2], sys.argv[3])
    elif cmd == 'all':
        w = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 4
        tasks = [(b, p) for p in PRMS for b in BENCHES]
        with ProcessPoolExecutor(w) as ex:
            for b, p, s in ex.map(_task, tasks):
                print('finished', b, p, f'{s:.0f}s', flush=True)
        summarize()
    elif cmd == 'summarize':
        summarize()
    print(f'total {time.time() - t0:.0f}s')
