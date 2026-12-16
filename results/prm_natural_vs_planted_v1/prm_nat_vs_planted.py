"""PRM vs telemetry on the natural-vs-planted metrics (doc NATURAL_VS_PLANTED_HE v2, section 7 gap).

Question: does the PRM also weaken on natural errors (ProcessBench, Hard2Verify, DeltaBench) relative to planted errors
(PRMBench, Socratic-PRMBench)? Same metric code for every score, on the same answers.

Scores (all STORED, no inference, no fitting):
  PRM-7B   Qwen2.5-Math-PRM-7B   risk = logit(1 - reward)          (answer-z for the cross-answer metric)
  PRM-72B  Qwen2.5-Math-PRM-72B  same
  TELE     standalone Qwen2.5-Math-7B-Instruct telemetry, stored L-SML on the 16 channels (TELE_N16, R0, label-free)
Benchmarks: PRMBench (6,969 rows, raw 1-based error_steps), Socratic, ProcessBench (3,400), Hard2Verify (181 scored),
DeltaBench (1,236, long-context ext cells). Full sets, not the dev half used in the doc.

Metrics (wrong answer = has an error step; k = first error index, 0-based):
  hit@1        argmax step == k (ties -> earliest).            chance = mean 1/n.
  onset AUC    per wrong answer with k>=1: P(s_k > s_j), j<k (ties 0.5); mean over answers.
  null         same AUC on CLEAN answers with a pseudo error at the same k, same length n (nearest length >k if none);
  excess       onset AUC - null (paired per wrong answer).
  PM-AUC       position-matched first-error AUC: first-error steps vs valid-prefix steps (before first error, or any step
               of a clean answer) at the SAME step index, from any answer; strata weighted by #first errors. answer-z scores.
  argmax loc   share of wrong answers whose argmax is before / at / after k; for misses, after-share vs uniform choice.
Bootstrap: 1000 resamples of wrong answers (null and position pool held fixed), 95% percentile CI.
"""
import json, sys
from pathlib import Path
import numpy as np

UP = Path(sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads/hd_collection_data')
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RNG = np.random.default_rng(20261216)
NB = 1000
CAP = 30


def logit_risk(rew):
    p = np.clip(1 - rew, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def split(x, off):
    return [x[a:b] for a, b in zip(off[:-1], off[1:])]


def load_prmbench():
    meta = {r['idx']: r for r in json.loads((ROOT / 'results/advisor_completion_2026-10-11/inputs/prmbench_meta.json').read_text())['rows']}
    S7 = np.load(UP / 'prmbench_standalone/ABL5_SCORES_qwen_prm_7b__standalone.npz')
    S72 = np.load(UP / 'prmbench/ABL5_SCORES_qwen_prm_72b.npz')
    ids = S7['row_ids'].astype(str); off = S7['offsets'].astype(np.int64)
    assert np.array_equal(ids, S72['row_ids'].astype(str)) and np.array_equal(off, S72['offsets'])
    err = np.zeros(off[-1], bool)
    for j, i in enumerate(ids):
        a, b = off[j], off[j + 1]; assert b - a == meta[i]['n_steps']
        err[a:b] = np.isin(np.arange(1, b - a + 1), meta[i]['error_steps'])
    sc = {'PRM-7B': logit_risk(S7['reward']), 'PRM-72B': logit_risk(S72['reward']), 'TELE': S7['score__TELE_N16'].astype(float)}
    return dict(off=off, err=err, scores=sc, n=len(ids))


def load_cab(bench):
    G = {g['uid']: g for g in json.load(open(UP / f'crop_ares_v1/gold/{bench}.json'))}
    out = {}
    for prm, name in (('qwen_prm', 'PRM-7B'), ('qwen_prm_72b', 'PRM-72B')):
        S = np.load(UP / f'crop_ares_v1/scores/SCORES_sa_{prm}_{bench}.npz')
        uids = S['uids'].astype(str); lens = S['nonempty_lengths'].astype(int); ne = S['nonempty'].astype(bool)
        corr = np.concatenate([np.asarray(G[u]['correct'], bool) for u in uids]); assert len(corr) == len(ne)
        starts = np.r_[0, np.cumsum(lens)]
        off = np.r_[0, np.cumsum([ne[starts[j]:starts[j + 1]].sum() for j in range(len(uids))])].astype(np.int64)
        ne_idx = np.cumsum(ne) - 1; rows = np.flatnonzero(ne)
        err = ~corr[rows]
        if 'off' in out:
            assert np.array_equal(out['off'], off) and np.array_equal(out['err'], err) and np.array_equal(out['uids'], uids)
        out.update(off=off, err=err, uids=uids, n=len(uids))
        out.setdefault('scores', {})[name] = S['score__PRM'][ne_idx[rows]].astype(float)
        if prm == 'qwen_prm':
            out['scores']['TELE'] = S['score__TELE_N16'][ne_idx[rows]].astype(float)
    return out


# ---------------------------------------------------------------------------------------------------- metrics
def answer_z(x, off):
    z = np.zeros(len(x))
    for a, b in zip(off[:-1], off[1:]):
        v = x[a:b]; sd = v.std(); z[a:b] = 0 if sd < 1e-12 else (v - v.mean()) / sd
    return z


def onset_auc(s, k):
    prev = s[:k]
    return float(((s[k] > prev).sum() + .5 * (s[k] == prev).sum()) / k)


def prepare(d, sname):
    off, err = d['off'], d['err']
    s = d['scores'][sname]
    S, E = split(s, off), split(err, off)
    Z = split(answer_z(s, off), off)
    wrong = [i for i, e in enumerate(E) if e.any()]
    clean = [i for i, e in enumerate(E) if not e.any()]
    k = {i: int(np.argmax(E[i])) for i in wrong}
    return S, E, Z, wrong, clean, k


def per_answer(S, E, Z, wrong, clean, k):
    """Per-wrong-answer quantities; nulls and the position-matched pool use the full clean / valid sets (fixed)."""
    n = {i: len(S[i]) for i in range(len(S))}
    by_len = {}
    for c in clean: by_len.setdefault(n[c], []).append(c)
    lens = np.array(sorted(by_len)); cache = {}
    val = {}
    for i in wrong:
        for j in range(k[i]): val.setdefault(min(j, CAP), []).append(Z[i][j])
    for c in clean:
        for j in range(n[c]): val.setdefault(min(j, CAP), []).append(Z[c][j])
    val = {p: np.sort(np.asarray(v)) for p, v in val.items()}
    rows = []
    for i in wrong:
        am = int(np.argmax(S[i])); ki = k[i]; ni = n[i]
        r = dict(hit=float(am == ki), chance=1 / ni, loc=int(np.sign(am - ki)),
                 miss_after=(float(am > ki) if (am != ki and ni > 1) else np.nan),
                 miss_unif=((ni - ki - 1) / (ni - 1) if (am != ki and ni > 1) else np.nan),
                 onset=np.nan, null=np.nan, pm=np.nan)
        if ki >= 1:
            r['onset'] = onset_auc(S[i], ki)
            if len(clean) >= 20:
                L = ni if ni in by_len else None
                if L is None:
                    ok = lens[lens > ki]
                    L = int(ok[np.argmin(np.abs(ok - ni))]) if len(ok) else None
                if L is not None:
                    key = (L, ki)
                    if key not in cache: cache[key] = np.mean([onset_auc(S[c], ki) for c in by_len[L]])
                    r['null'] = cache[key]
        p = min(ki, CAP)
        if p in val:
            v = val[p]; e = Z[i][ki]
            r['pm'] = (np.searchsorted(v, e, 'left') + .5 * (np.searchsorted(v, e, 'right') - np.searchsorted(v, e, 'left'))) / len(v)
        rows.append(r)
    return {q: np.array([r[q] for r in rows], float) for q in rows[0]}


def summarize(A, idx=None):
    A = A if idx is None else {q: v[idx] for q, v in A.items()}
    nm = np.nanmean
    ok = ~np.isnan(A['null']) & ~np.isnan(A['onset'])
    return dict(hit1=nm(A['hit']), hit1_chance=nm(A['chance']), before=nm(A['loc'] < 0), at=nm(A['loc'] == 0),
                after=nm(A['loc'] > 0), miss_after=nm(A['miss_after']), miss_after_uniform=nm(A['miss_unif']),
                onset_auc=nm(A['onset']), null=(nm(A['null'][ok]) if ok.any() else np.nan),
                excess=(nm(A['onset'][ok] - A['null'][ok]) if ok.any() else np.nan), n_null=int(ok.sum()),
                pm_auc=nm(A['pm']))


def run_cell(d, sname):
    S, E, Z, wrong, clean, k = prepare(d, sname)
    A = per_answer(S, E, Z, wrong, clean, k)
    point = summarize(A)
    keys = ['hit1', 'onset_auc', 'excess', 'pm_auc', 'after', 'miss_after']
    W = len(wrong); boots = {q: [] for q in keys}
    for _ in range(NB):
        m = summarize(A, RNG.integers(0, W, W))
        for q in keys: boots[q].append(m[q])
    boots = {q: np.asarray(v) for q, v in boots.items()}
    ci = {q: (float(np.nanpercentile(boots[q], 2.5)), float(np.nanpercentile(boots[q], 97.5))) for q in keys}
    point = {q: float(v) if not isinstance(v, int) else v for q, v in point.items()}
    point.update(n_answers=len(S), n_wrong=W, n_clean=len(clean))
    return point, ci, boots


def main():
    cells = {'PRMBench': load_prmbench(), 'Socratic': load_cab('socratic'), 'ProcessBench': load_cab('processbench'),
             'Hard2Verify': load_cab('hard2verify'), 'DeltaBench': load_cab('deltabench_ext')}
    kind = {'PRMBench': 'planted', 'Socratic': 'planted', 'ProcessBench': 'natural', 'Hard2Verify': 'natural', 'DeltaBench': 'natural'}
    res, B = [], {}
    for b, d in cells.items():
        for s in ('PRM-7B', 'PRM-72B', 'TELE'):
            p, ci, boots = run_cell(d, s); B[(b, s)] = boots
            res.append(dict(benchmark=b, kind=kind[b], score=s, **p, ci=ci))
            print(f"{b:12s} {s:7s} hit1 {p['hit1']:.3f} onset {p['onset_auc']:.3f} null {p['null']:.3f} exc {p['excess']:.3f} "
                  f"pm {p['pm_auc']:.3f} b/a/a {p['before']:.2f}/{p['at']:.2f}/{p['after']:.2f} missafter {p['miss_after']:.2f} vs {p['miss_after_uniform']:.2f}", flush=True)
    # planted-minus-natural gap per score, and PRM gap vs TELE gap (bootstrap: independent resamples per benchmark)
    gaps = []
    P, N = ['PRMBench', 'Socratic'], ['ProcessBench', 'Hard2Verify', 'DeltaBench']
    for q in ('hit1', 'pm_auc', 'onset_auc'):
        for s in ('PRM-7B', 'PRM-72B', 'TELE'):
            bp = np.mean([B[(b, s)][q] for b in P], 0); bn = np.mean([B[(b, s)][q] for b in N], 0)
            pt = lambda bs: np.mean([next(r[q] for r in res if r['benchmark'] == b and r['score'] == s) for b in bs])
            g = bp - bn
            gaps.append(dict(metric=q, score=s, planted=pt(P), natural=pt(N), gap=pt(P) - pt(N),
                             ci=(float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5)))))
        for s in ('PRM-7B', 'PRM-72B'):
            gp = np.mean([B[(b, s)][q] for b in P], 0) - np.mean([B[(b, s)][q] for b in N], 0)
            gt = np.mean([B[(b, 'TELE')][q] for b in P], 0) - np.mean([B[(b, 'TELE')][q] for b in N], 0)
            d = gp - gt
            gaps.append(dict(metric=q, score=f'{s} gap - TELE gap', gap=float(np.mean(d)),
                             ci=(float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))))
    # each benchmark vs PRMBench (the doc's main planted reference): change in the score, and PRM change - TELE change
    for q in ('hit1', 'pm_auc', 'onset_auc'):
        for b in ['Socratic'] + N:
            row = dict(metric=q, benchmark=b)
            dt = B[(b, 'TELE')][q] - B[('PRMBench', 'TELE')][q]
            for s in ('PRM-7B', 'PRM-72B', 'TELE'):
                pt = lambda bb: next(r[q] for r in res if r['benchmark'] == bb and r['score'] == s)
                row[s] = pt(b) - pt('PRMBench')
                if s != 'TELE':
                    dd = (B[(b, s)][q] - B[('PRMBench', s)][q]) - dt
                    row[f'{s}-TELE'] = (float(np.mean(dd)), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5)))
            gaps.append(row)
    for g in gaps: print(g)
    (OUT / 'RESULTS.json').write_text(json.dumps(dict(cells=res, gaps=gaps), indent=1))


if __name__ == '__main__':
    main()
