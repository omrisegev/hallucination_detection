"""Stage D: limited data (PROTOCOL.md section 6). Everything learned (w, g, HW psi / eta) is fitted on a sampled share
of question groups only; every answer is scored. NC-HW only. Same folds as Stage B.

    python stage2.py            -> RESULTS_stage2.json, stage2.log
"""
import json
import time

import numpy as np

import cells as CL
import estimators as ES

HERE = CL.HERE; PB, E = CL.PB, CL.E
FRACTIONS, SEEDS = [.10, .25, .50], range(5)


def score(bench, C, F):
    ev, off = C['ev'], C['off']
    if bench == 'processbench':
        return PB.metrics(ev['D'], PB.preds_from_flags(off, F))['avg_f1']
    c, ae = ev['c'], np.asarray(ev['ans_eval'], bool)
    Cm = E.counts_by_answer(c, F, False) * ae[:, None]
    return (1. if bench == 'prmbench' else 100.) * float(E.official_from_counts(Cm.sum(0), c.bench))


def run_cell(bench, prm, S1):
    t0 = time.time(); C = CL.load(bench, prm); off, p, V, X, groups, rank = C['off'], C['p'], C['V'], C['X'], C['groups'], C['rank']
    s1 = S1['cells'].get(f'{bench}|{prm}', {})
    if 'NC-HW' not in s1.get('rows', {}):
        return dict(skipped='not estimable in Stage B')
    fold = ES.group_folds(groups, 5, 0); h = ES.strata_position(off); a = ES.answer_of_step(off)
    full = s1['rows']['NC-HW']['score']
    curve, fails = {}, {}
    for f in FRACTIONS:
        vals = []
        for sd in SEEDS:
            u = np.unique(groups); pick = np.random.default_rng(1000 + sd).choice(u, max(2, int(round(f * len(u)))), replace=False)
            tr = np.isin(groups, pick)
            try:
                s, _ = ES.student_oof(X, p, fold, off, train_ans=tr)
            except ES.Failure:
                fails[str(f)] = fails.get(str(f), 0) + 1; continue
            g = ES.isotonic_oof(s, V, fold, off, train_ans=tr); use = tr[a]
            r_V = V[use].mean()
            hw = ES.hui_walter(V[use], (s > np.quantile(s[use], 1 - r_V))[use], h[use])
            _, q = ES.step_posterior(g, V, hw['psi'], hw['eta'])
            vals.append(score(bench, C, ES.topk_flags(rank, off, ES.count_from_q(q, off))))
        curve[str(f)] = vals
    curve['1.0'] = [full]
    out = dict(curve=curve, student_failures=fails, full=full, full_ci=s1.get('nc_hw_score_ci'), seconds=time.time() - t0)
    print(bench, prm, {k: (round(float(np.mean(v)), 2) if v else None, len(v)) for k, v in curve.items()}, f"{out['seconds']:.0f}s", flush=True)
    return out


def main():
    S1 = json.loads((HERE / 'RESULTS_stage1.json').read_text())
    R = {'note': 'Stage D, appendix (all cells failed Stage B).', 'fractions': FRACTIONS + [1.0], 'cells': {}}
    for b in CL.BENCHES:
        for p in CL.PRMS:
            R['cells'][f'{b}|{p}'] = run_cell(b, p, S1)
    claim = {}
    for p in CL.PRMS:
        c = R['cells'].get(f'prmbench|{p}', {})
        if c.get('curve', {}).get('0.25') and c.get('full_ci'):
            m = float(np.mean(c['curve']['0.25'])); claim[p] = bool(c['full_ci']['lo'] <= m <= c['full_ci']['hi'])
    R['claim_25pct_inside_full_ci_prmbench'] = claim
    (HERE / 'RESULTS_stage2.json').write_text(json.dumps(R, indent=1, default=float))
    print('CLAIM (25% inside full CI, PRMBench):', claim)


if __name__ == '__main__':
    main()
