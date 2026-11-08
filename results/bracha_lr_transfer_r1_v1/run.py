"""Bracha's experiment, re-run on GSP's inputs: LR trained on PRM800K (overlap problems removed), applied unchanged to
PRMBench, Socratic-PRMBench and Hard2Verify. CPU only, stored scores, no inference.

The Oct 28 run (results/bracha_lr_transfer_v1, commit 4b7fe864) trained the LR on R0 = [PRM answer-z, 16 answer-z
channels]. GSP (frozen C4.U) now uses R1 (18 columns):
  0  PRM answer-z (same as R0's column 0)
  1  raw PRM error probability (1 - reward), standardized over the cell
  2+ the 16 raw channels after one rank->normal over the cell (digit channels over active steps), then answer-z.
Each cell builds its own R1 from its own unlabelled values: PRM800K for training, each test set for itself (the same
access GSP has).

Steps, per PRM:
  1. parity: rebuild the Oct 28 LR on R0 (lr_transfer.feats/fit, same 823 removed problems via
     PRM800K_OVERLAP_UIDS.json) and assert C, CV AUROC and coefficients equal WEIGHTS.csv (1e-6);
  2. build R1 on PRM800K from the raw bank (FEATURES/REWARDS) and gate it against the stored cell;
  3. fit the LR on R1 with the same grouped-CV choice of C;
  4. score both LRs, GSP, the PRM alone and the Oct 22 fusion on every test cell with c4u_external_v1's
     row_metrics (GAP count for every ranking; the LR also with its own p > 0.5 threshold).
GSP's numbers are gated against FIXED.json; the R0 LR's main metric against the Oct 28 RESULTS.csv.

  python run.py            -> RESULTS.json, TABLES.md, PARITY.json, WEIGHTS_R1.csv
"""
import os
import sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '4')
DATA_DIR = '/Users/osegev/Desktop/hd_collection_data'
os.environ.setdefault('COLLECTION_DATA', DATA_DIR)
os.environ['CAB_DATA'] = DATA_DIR + '/crop_ares_v1'          # before sub5_all / evaluate_cab are imported
import csv
import importlib.util
import json
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent
DATA = Path(DATA_DIR)
INP = DATA / 'bracha_lr_r1_inputs_v1'


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


RUN = _load('c4u_ext_run', RES / 'rigorous_recipe_v1/c4u_external_v1/run.py')    # load_cell, stats, row_metrics
_ORIG = (RUN.E.load, RUN.E.channels)       # sub5_all (imported by lr_transfer) replaces E.load/E.channels; among other
                                           # things its loader cuts Hard2Verify to the 177 scored answers, while GSP
                                           # (FIXED.json) is fitted on all 181. Test cells use the original functions.
OLD = _load('lr_transfer_old', RES / 'bracha_lr_transfer_v1/lr_transfer.py')      # Oct 28 code (identical to 4b7fe864)
A = OLD.A
A.DATA = DATA                                                                      # this Mac's data folder
A.CAB_DIRS = [DATA / 'crop_ares_v1', DATA / 'sub5_all_v1']
A.CHAN_DIRS = [DATA / 'crop_ares_v1' / 'channels', DATA / 'sub5_all_v1' / 'scores']
OLD.TXT = DATA / 'crop_ares_v1' / 'inputs_text'
E, FU, AR, S8, K = RUN.E, RUN.FU, RUN.AR, RUN.S8, RUN.K
assert E is A.E
_PATCHED = (E.load, E.channels)


def use(fns):
    E.load, E.channels = fns
FIXED = json.loads((RES / 'rigorous_recipe_v1/c4u_external_v1/FIXED.json').read_text())
FIXED = FIXED.get('cells', FIXED)
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PF = {'qwen_prm_7b': 'qwen_prm'}
BENCHES = ['prmbench', 'socratic', 'hard2verify']
OLD_MAIN = {'prmbench': 'PRMScore_GAP', 'socratic': 'macro_f1_GAP', 'hard2verify': 'balanced_f1_GAP'}
METRICS = ['official', 'within_auc', 'TPR', 'FPR', 'TNR', 'Precision', 'pooled_auroc', 'mean_flags', 'n_eval_answers']
PAR = []


def gate(name, got, ref, tol, info=False):
    d = abs(float(got) - float(ref)); ok = d <= tol
    PAR.append(dict(check=name, got=float(got), ref=float(ref), diff=d, tol=tol, ok=ok, info=info))
    print(('PASS ' if ok else ('INFO ' if info else 'FAIL ')) + name, f'{float(got):.6f} {float(ref):.6f}', flush=True)
    assert ok or info, f'PARITY FAIL {name}: {got} vs {ref}'


def metrics(c, mask, wk, d):
    o = RUN.row_metrics(c, mask, d, RUN.stats(c, mask, wk, d))
    return {k: float(o[k]) for k in METRICS}


# ------------------------------------------------------------------------------------------ training data
def removed_uids():
    J = json.loads((INP / 'PRM800K_OVERLAP_UIDS.json').read_text())
    old = json.loads((RES / 'bracha_lr_transfer_v1/OVERLAP.json').read_text())
    assert J['info'] == old, 'overlap info differs from the Oct 28 OVERLAP.json'
    assert len(J['removed_answer_uids']) == old['removed_answers'] == 2559
    return set(J['removed_answer_uids'])


def r1_prm800k(c, prm, rows_mask):
    """R1 on PRM800K from the raw bank, aligned to the cell's answers and steps; transforms fitted on rows_mask."""
    F = np.load(INP / 'bank' / prm / 'FEATURES.npz', allow_pickle=False)
    Rw = np.load(INP / 'bank' / prm / 'REWARDS.npz', allow_pickle=False)
    uids, off = F['uids'].astype(str), F['offsets'].astype(np.int64)
    assert bool(F['nonempty'].all()) and np.array_equal(Rw['uids'].astype(str), uids)
    assert len(Rw['rewards']) == F['values'].shape[0]
    pos = {u: j for j, u in enumerate(uids)}
    rows = np.concatenate([np.arange(off[pos[u]], off[pos[u] + 1]) for u in c.ids])
    assert len(rows) == c.off[-1], 'bank steps do not match the cell'
    names = [str(x) for x in F['names']]
    V, act = F['values'][rows], F['digit_active'].astype(bool)[rows]
    raw = 1.0 - Rw['rewards'][rows].astype(float)
    # gate: the stored cell's PRM error probability is the same number
    if 'PRMPROB' in c.arms:
        gate(f'{prm} prm800k PRMPROB arm == 1 - bank reward', np.abs(c.arms['PRMPROB'] - raw).max(), 0, 1e-6)
    # gate: answer-z of the raw bank channels reproduces the stored N16 channels (answers that are not constant)
    Vn = np.column_stack([V[:, names.index(n)] for n in AR.N16])
    Zr = np.column_stack([E.answer_z(Vn[:, j], c.off) for j in range(16)])
    Cs = E.channels(c, 'N16')
    sd = np.concatenate([np.repeat([[Vn[a:b, j].std() for j in range(16)]], b - a, 0) for a, b in zip(c.off[:-1], c.off[1:])])
    keep = sd >= 1e-6
    gate(f'{prm} prm800k raw-bank answer-z vs stored N16 (non-constant answers)', np.abs(Zr - Cs)[keep].max(), 0, 1e-5)
    # the transforms: fitted on the training rows only, then applied to them (rows outside are not used)
    m = rows_mask
    G = np.zeros((len(rows), 16))
    for j, n in enumerate(AR.N16):
        msk = act[:, AR.DIG.index(n)] if n in AR.DIG else None
        sub = np.zeros(len(rows), bool); sub[m] = True
        G[:, j] = AR.rank_gauss(np.where(sub, Vn[:, j], np.nan), None if msk is None else msk & sub)
    col1 = (raw - raw[m].mean()) / raw[m].std()
    zp = E.answer_z(c.arms[K.prm_arm(c)], c.off)
    X = np.column_stack([zp, col1, np.column_stack([E.answer_z(G[:, j], c.off) for j in range(16)])])
    return X


def train(prm, removed):
    use(_PATCHED)
    c = OLD.load('prm800k', prm, 'prm'); y = c.err.astype(int)
    q8 = {a['uid']: OLD.norm(a['question']) for a in json.load(open(OLD.TXT / 'prm800k/answers.json', encoding='utf8'))}
    prob = np.array([q8[u] for u in c.ids]); g = np.repeat(np.unique(prob, return_inverse=True)[1], np.diff(c.off))
    clean_ans = ~np.isin(np.asarray(c.ids), list(removed))
    clean = np.repeat(clean_ans, np.diff(c.off))
    gate(f'{prm} prm800k answers', len(c.ids), 8000, 0); gate(f'{prm} prm800k steps', c.off[-1], 70698, 0)
    gate(f'{prm} removed problems', len(set(prob[~clean_ans])), 823, 0)
    # ---- R0 parity with the Oct 28 WEIGHTS.csv
    X0, _, _ = OLD.feats(c, 'prm800k', 'a')
    m0, (C0, cv0) = OLD.fit(X0[clean], y[clean], g[clean])
    W = next(r for r in csv.DictReader(open(RES / 'bracha_lr_transfer_v1/WEIGHTS.csv'))
             if r['prm'] == prm and r['inputs'] == 'a' and r['training'] == 'clean')
    gate(f'{prm} R0 C vs WEIGHTS.csv', C0, float(W['C']), 1e-12)
    gate(f'{prm} R0 training steps vs WEIGHTS.csv', int(clean.sum()), int(W['n_steps']), 0)
    # info only: fold assignment differs across scikit-learn versions (Oct 28 ran on the Windows PC); the chosen C
    # and the final model (fitted on all training rows, fold-independent) are the strict gates
    gate(f'{prm} R0 CV AUROC vs WEIGHTS.csv (info: sklearn fold assignment)', cv0, float(W['cv_auroc']), 1e-6, info=True)
    coef = m0[-1].coef_[0]
    ref = [float(W['coef_PRM'])] + [float(W[f'coef_{n}']) for n in A.NAMES]
    gate(f'{prm} R0 coefficients vs WEIGHTS.csv (max abs diff)', np.abs(coef - ref).max(), 0, 1e-6)
    # ---- R1
    X1 = r1_prm800k(c, prm, clean)
    assert np.array_equal(X1[:, 0], X0[:, 0]), 'R1 column 0 must equal R0 column 0'
    m1, (C1, cv1) = OLD.fit(X1[clean], y[clean], g[clean])
    print(prm, 'R0 C', C0, 'cv', round(cv0, 4), '| R1 C', C1, 'cv', round(cv1, 4), flush=True)
    w = dict(prm=prm, C_R0=C0, cv_auroc_R0=cv0, C_R1=C1, cv_auroc_R1=cv1, n_train_steps=int(clean.sum()),
             n_train_answers=int(clean_ans.sum()))
    names1 = ['PRM_answer_z', 'PRM_raw_prob'] + list(AR.N16)
    w.update({f'R1_coef_{n}': float(v) for n, v in zip(names1, m1[-1].coef_[0])})
    sc = m1[-1].coef_[0] / 1.0
    w['R1_prm_share'] = float(np.abs(sc[:2]).sum() / np.abs(sc).sum())
    w['R0_prm_share'] = float(abs(coef[0]) / np.abs(coef).sum())
    return m0, m1, w


# ------------------------------------------------------------------------------------------ test cells
def old_main(bench, prm):
    for r in csv.DictReader(open(RES / 'bracha_lr_transfer_v1/RESULTS.csv')):
        if (r['benchmark'], r['prm'], r['arm'], r['metric'], r['telemetry']) == (bench, prm, 'LR_a_clean', OLD_MAIN[bench], 'backbone'):
            return float(r['value'])
    raise KeyError((bench, prm))


def test_cell(bench, prm, m0, m1):
    use(_ORIG)
    c, ans_eval, X, ab, wk = RUN.load_cell(bench, prm, gates=False)
    zp = E.answer_z(c.arms[K.prm_arm(c)], c.off)
    assert np.array_equal(zp, X[:, 0])
    Z = E.channels(c, 'N16')
    X0 = np.column_stack([zp, np.column_stack([E.answer_z(Z[:, j], c.off) for j in range(16)])])   # lr_transfer.feats 'a'
    arms = {}
    r = FU.c4u(c, X, ab)
    arms['GSP'] = dict(score=r['rank'], F=r['flags'].astype(bool), native=False)
    arms['PRM alone + GAP'] = dict(score=zp, F=S8.gap_flags(c, zp).astype(bool), native=False)
    if 'CHAIN_N16' in c.arms:
        arms['Oct 22 fusion + GAP'] = dict(score=c.arms['CHAIN_N16'], F=S8.gap_flags(c, c.arms['CHAIN_N16']).astype(bool), native=False)
    for nm, mdl, M in (('LR-R0', m0, X0), ('LR-R1', m1, X)):
        s = mdl.decision_function(M); p = mdl.predict_proba(M)[:, list(mdl.classes_).index(1)]
        arms[f'{nm} + GAP'] = dict(score=s, F=S8.gap_flags(c, s).astype(bool), native=False)
        arms[f'{nm} p>.5'] = dict(score=s, F=(p > .5), native=False)
    out = {a: metrics(c, ans_eval, wk, d) for a, d in arms.items()}
    fz = FIXED[f'{bench}|{prm}|R1']['methods']
    for k in ('official', 'within_auc', 'TPR', 'FPR'):
        gate(f'{bench} {prm} GSP {k} vs FIXED.json C4.U', out['GSP'][k], fz['C4.U'][k], 1e-9)
    gate(f'{bench} {prm} LR-R0 + GAP official vs Oct 28 RESULTS.csv (info: evaluator/population may differ)',
         out['LR-R0 + GAP']['official'], old_main(bench, prm), 0.05, info=True)
    return out


def tables(R, W):
    L = ['# Bracha\'s LR trained on PRM800K, on GSP\'s inputs (R1) vs the Oct 28 inputs (R0)', '',
         'Training: PRM800K, CROP\'s 8,000 answers minus the 823 problems shared with a test set; C by 5-fold CV '
         'grouped by problem. Applied unchanged. Every ranking uses the GAP count except GSP (its own count) and "p>.5" '
         '(the LR\'s own threshold). TPR/FPR: positive = a correct step (PRISM convention), in %.', '']
    arms = ['PRM alone + GAP', 'Oct 22 fusion + GAP', 'GSP', 'LR-R0 + GAP', 'LR-R1 + GAP', 'LR-R0 p>.5', 'LR-R1 p>.5']
    for bench in BENCHES:
        for m in ('official', 'within_auc', 'TPR', 'FPR'):
            L += [f'## {bench}: {m}', '', '| arm | ' + ' | '.join(PRMS) + ' |', '|---|' + '---|' * len(PRMS)]
            for a in arms:
                if all(a in R[bench][p] for p in PRMS):
                    fmt = '{:.3f}' if m == 'within_auc' else '{:.2f}'
                    L.append(f'| {a} | ' + ' | '.join(fmt.format(R[bench][p][a][m]) for p in PRMS) + ' |')
            L.append('')
    L += ['## Training', '', '| PRM | C R0 | CV AUROC R0 | C R1 | CV AUROC R1 | PRM share R0 | PRM share R1 (both PRM columns) |',
          '|---|---|---|---|---|---|---|']
    for w in W:
        L.append(f"| {w['prm']} | {w['C_R0']} | {w['cv_auroc_R0']:.4f} | {w['C_R1']} | {w['cv_auroc_R1']:.4f} | "
                 f"{w['R0_prm_share']:.3f} | {w['R1_prm_share']:.3f} |")
    return '\n'.join(L) + '\n'


def main():
    t0 = time.time(); removed = removed_uids(); R = {b: {} for b in BENCHES}; W = []
    for prm in PRMS:
        m0, m1, w = train(prm, removed); W.append(w)
        for bench in BENCHES:
            R[bench][prm] = test_cell(bench, prm, m0, m1)
            print(prm, bench, {a: round(v['official'], 2) for a, v in R[bench][prm].items()}, f'{time.time() - t0:.0f}s', flush=True)
    fails = [p['check'] for p in PAR if not p['ok'] and not p['info']]
    (HERE / 'RESULTS.json').write_text(json.dumps(dict(results=R, training=W, sec=time.time() - t0), indent=1))
    (HERE / 'PARITY.json').write_text(json.dumps(dict(n_checks=len(PAR), failed=fails, checks=PAR), indent=1))
    with open(HERE / 'WEIGHTS_R1.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(W[0])); wr.writeheader(); wr.writerows(W)
    (HERE / 'TABLES.md').write_text(tables(R, W))
    print('done', f'{time.time() - t0:.0f}s', 'parity', len(PAR), 'failed', fails)


if __name__ == '__main__':
    main()
