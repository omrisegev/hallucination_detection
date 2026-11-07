"""Freeze and drift check for C4U-parisi-within-jaffe-cross-v1.

python freeze.py --write   once: computes the 8 cells, asserts parity, writes FROZEN_C4U.json (refuses if it exists)
python freeze.py           check: recomputes everything and exits 1 on any drift from FROZEN_C4U.json

Parity (asserted on every run):
  rank and flags bitwise equal review_after_stage4/lit_within/run.py:method(c, X, ab, flip=False, wmode='U');
  PRMScore and within-AUC equal lit_within/RESULTS.json (C4.U) and refit_bootstrap/RESULTS.json row 0 (< 1e-9).
Drift check: code hashes of every repo file the recipe and this script load (CRLF normalized to LF), input and label
hashes per cell, flags hash (exact), rank hash rounded to 1e-9, PRMScore / within-AUC / prevalence (< 1e-9).
Labels are used only to score."""
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RR = HERE.parent
REPO = RR.parents[1]
sys.path.insert(0, str(HERE))
import c4u as F  # noqa: E402

C, E, S8, M = F.C, F.E, F.C.S8, F.M
_s = importlib.util.spec_from_file_location('rr_lit_within', RR / 'review_after_stage4/lit_within/run.py')
L = importlib.util.module_from_spec(_s); sys.modules['rr_lit_within'] = L; _s.loader.exec_module(L)
OUT = HERE / 'FROZEN_C4U.json'
CELLS = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
REF_LW = json.loads((RR / 'review_after_stage4/lit_within/RESULTS.json').read_text())
REF_RB = json.loads((RR / 'refit_bootstrap/RESULTS.json').read_text())['summary']
DIAG = json.loads((RR / 'refit_bootstrap/DIAG.json').read_text())


def sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def code_manifest():
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f:
            continue
        p = Path(f).resolve()
        if p.suffix == '.py' and p.is_file() and REPO in p.parents and '.venv' not in p.parts:
            out[str(p.relative_to(REPO))] = file_sha(p)
    return dict(sorted(out.items()))


def cell(bench, prm, rep):
    key = f'{bench}|{prm}|{rep}'
    c, ans_eval, X, ab, wk = F.load(bench, prm, rep); off = c.off
    r = F.c4u(c, X, ab)
    ref = L.method(c, X, ab, False, 'U')
    assert np.array_equal(r['rank'], ref['rank']) and np.array_equal(r['flags'], ref['F0']), f'parity vs lit_within {key}'
    wa = E.per_answer_auc(c.err, r['rank'], off, wk); wa[~ans_eval] = np.nan
    pt = S8.point(c, (wa, E.counts_by_answer(c, r['flags']) * ans_eval[:, None]))
    lw, rb = REF_LW[key]['C4.U'], REF_RB[key]['arms']['C4.U']
    assert abs(pt['gap_prmscore'] - lw['gap_prmscore']) < 1e-9 and abs(pt['within_auc'] - lw['within_auc']) < 1e-9, f'score parity {key}'
    assert abs(pt['gap_prmscore'] - rb['prm']['point']) < 1e-9 and abs(pt['within_auc'] - rb['auc']['point']) < 1e-9, f'refit row-0 parity {key}'
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    con = REF_RB[key]['contrasts']
    return key, dict(
        n_answers=int(len(off) - 1), n_steps=int(off[-1]), n_eval_answers=int(ans_eval.sum()),
        input_sha256=sha(X, ab[1], off, ans_eval, np.zeros(0) if wk is None else wk),
        label_sha256=sha(err, keep),
        K=len(r['groups']), group_sizes=[len(i) for i in r['groups']], groups=[i.tolist() for i in r['groups']],
        unassigned_columns=r['unassigned'], anchor_group=r['anchor_group'],
        weights=[np.round(w, 4).tolist() for w in r['weights']], c4_sign=r['c4_sign'].astype(int).tolist(),
        prevalence=r['prevalence'], n_flags=int(r['flags'].sum()), flags_per_error=float(lw['fl_err']),
        answers_with_zero_flags=int((r['k'] == 0).sum()),
        flags_sha256=sha(r['flags'].astype(np.uint8)), rank_sha256_exact=sha(r['rank']), rank_sha256_r9=sha(np.round(r['rank'], 9)),
        prmscore=pt['gap_prmscore'], within_auc=pt['within_auc'],
        refit_bootstrap=dict(
            B=REF_RB[key]['B'], prmscore_sd=rb['prm']['refit_sd'], within_auc_sd=rb['auc']['refit_sd'],
            collapse_share=DIAG[key]['collapse_share']['C4.U'],
            **{f'minus_{b}': dict(point=con[f'C4.U - {b}']['prm']['point'], refit_ci=con[f'C4.U - {b}']['prm']['refit_ci'],
                                  within_auc_point=con[f'C4.U - {b}']['auc']['point'], within_auc_refit_ci=con[f'C4.U - {b}']['auc']['refit_ci'])
               for b in ('C10.EQ', 'C4.Us', 'AUTO+GAP', 'TELE16+GAP')}))


def compare(old, new, path=''):
    """List of drift messages between the frozen record and a recomputation (floats to 1e-9, rest exact)."""
    bad = []
    if isinstance(old, dict):
        for k in sorted(set(old) | set(new)):
            if k == 'rank_sha256_exact':
                continue
            if k not in old or k not in new:
                bad.append(f'{path}/{k}: missing on one side'); continue
            bad += compare(old[k], new[k], f'{path}/{k}')
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            bad += compare(a, b, f'{path}[{i}]')
    elif isinstance(old, float) or isinstance(new, float):
        if not (isinstance(old, (int, float)) and isinstance(new, (int, float)) and abs(old - new) < 1e-9):
            bad.append(f'{path}: {old} -> {new}')
    elif old != new:
        bad.append(f'{path}: {old} -> {new}')
    return bad


def main():
    write = '--write' in sys.argv
    if write and OUT.exists():
        sys.exit(f'{OUT.name} exists: the recipe is already frozen. A change needs a new recipe id, not a rewrite.')
    t0 = time.time(); cells = {}
    for b, p, rep in CELLS:
        k, v = cell(b, p, rep); cells[k] = v
        print(f'{k}: parity OK  PRMScore {v["prmscore"]:.4f}  within-AUC {v["within_auc"]:.4f}  K {v["K"]} '
              f'prev {v["prevalence"]:.3f}  zero-flag answers {v["answers_with_zero_flags"]}', flush=True)
    new = dict(recipe_id=F.RECIPE_ID, cells=cells, code_manifest=code_manifest())
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=sys.modules['scipy'].__version__ if 'scipy' in sys.modules else None)
    if write:
        rec = dict(
            recipe_id=F.RECIPE_ID, frozen_at='2026-11-07',
            decided_by="Omri, 2026-11-07: 'Freeze C4.U now', after the rule fixed before the refit bootstrap "
                       "(refit_bootstrap/README.md, Step 513) adopted C4.U",
            replaces='C10 (carried since Omri adopted it on 2026-11-04, Step 502)',
            spec='RECIPE.md', entry='c4u.py: c4u(c, X, ab) on load(bench, prm, rep); PRMBench rep R1, Socratic rep R0',
            evidence_status='development only: all 8 cells were inspected repeatedly in Steps 495-513; no untouched confirmation yet',
            versions=versions, **{k: v for k, v in new.items() if k != 'recipe_id'})
        OUT.write_text(json.dumps(rec, indent=1, default=float) + '\n')
        print(f'wrote {OUT.name}: {len(cells)} cells, {len(new["code_manifest"])} code files  ({time.time() - t0:.0f}s)')
        return
    old = json.loads(OUT.read_text())
    old = json.loads(json.dumps(dict(recipe_id=old['recipe_id'], cells=old['cells'], code_manifest=old['code_manifest'])))
    new = json.loads(json.dumps(new, default=float))
    bad = compare(old, new)
    exact = sum(old['cells'][k].get('rank_sha256_exact') == cells[k]['rank_sha256_exact'] for k in cells)
    if bad:
        print('DRIFT from the frozen recipe:\n  ' + '\n  '.join(bad[:40]))
        sys.exit(1)
    print(f'CHECK PASS: no drift in {len(cells)} cells and {len(new["code_manifest"])} code files; '
          f'rank bitwise identical in {exact}/{len(cells)}  ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
