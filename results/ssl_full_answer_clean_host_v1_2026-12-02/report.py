"""Format Stage B's RESULT.json into the README tables (markdown on stdout). Read-only: it never changes RESULT.json.
Written before any Stage B number was seen; tested on the synthetic-label logs/DRY_RUN.json.

  .venv/bin/python -B results/ssl_full_answer_clean_host_v1_2026-12-02/report.py [path/to/RESULT.json]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'RESULT.json'
D = json.loads(SRC.read_text())
SHORT = dict(processbench='PB', prmbench='PRMB')
CONTROLS = ('random', 'random_matched', 'random_matched_k')
COMP = ('truly_clean_share', 'k_le1_share', 'median_k_over_n')
out = []
w = out.append


def num(x, nd=2):
    return f'{x:.{nd}f}'


def pct(x):
    return f'{100 * x:.1f}%'


def taus(t):
    return ' / '.join(num(v, 4) for v in t) if isinstance(t, list) else num(t, 4)


def con(c):
    return f"{c['delta']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}], share <= 0 = {c['share_le0']:.4f}"


def cal_tau(arm):
    c = arm['calibration']
    return [x['tau'] for x in c] if isinstance(c, list) else c['tau']


w(f"Source: `{SRC.name}`. Scope: {D['scope']}. Draws: {D['n_random']} per control arm; "
  f"{D['recal_draws']} parent-bootstrap calibrations per corrected-score call; run time {D['seconds']} s.")
w(f"Provenance: protocol sha256 {D['protocol_sha256'][:12]} (gated {D['gated_protocol_sha256'][:12]}), "
  f"AMENDMENT_1.json {D['amendment_1_sha256'][:12]}, study.py {D['study_sha256'][:12]}.")
for b, R in D['benchmarks'].items():
    m, s = R['metric'], SHORT[b]
    w(f"\n## {s}: {R['n_answers']} dev answers ({R['fold_answers'][0]} / {R['fold_answers'][1]} by fold), "
      f"{R['n_groups']} question groups, {R['n_pairs']} full-answer pairs; metric {m}")
    w(f"Strata: length edges {R['strata']['length_edges']} ({R['strata']['n_length_strata']} strata); "
      f"k edges {R['strata']['k_edges']} ({R['strata']['n_k_strata']} strata).")
    for sc in ('original', 'corrected'):
        S = R['scores'][sc]
        C, I = S['cross_fitted'], S['in_sample']
        w(f"\n### {s}, {sc} score ({S['procedure']})\n")
        w(f"| arm | cross-fitted {m} (primary) | opened | tau (fold 0 / fold 1) | in-sample {m} | opened | tau |")
        w('|---|---|---|---|---|---|---|')

        def row(name, c, i, tc, ti):
            w(f"| {name} | {num(c[m])} | {pct(c['opened_share'])} | {taus(tc)} | {num(i[m])} | "
              f"{pct(i['opened_share'])} | {taus(ti)} |")
        row('full_all', C['full_all'], I['full_all'], cal_tau(C['full_all']), cal_tau(I['full_all']))
        row('full_clean (oracle)', C['full_clean'], I['full_clean'], cal_tau(C['full_clean']), cal_tau(I['full_clean']))
        w(f"| random: median of draws [5-95%] | {num(C['random']['metric']['median'])} "
          f"[{num(C['random']['metric']['p05'])}, {num(C['random']['metric']['p95'])}] | "
          f"{pct(C['random']['opened_share']['median'])} | | {num(I['random']['metric']['median'])} "
          f"[{num(I['random']['metric']['p05'])}, {num(I['random']['metric']['p95'])}] | "
          f"{pct(I['random']['opened_share']['median'])} | |")
        for kind, label in (('random', 'random at its median tau'), ('random_matched', 'random_matched (length) at median tau'),
                            ('random_matched_k', 'random_matched_k (error step) at median tau')):
            row(label, C[kind]['at_median_tau'], I[kind]['at_median_tau'], C[kind]['at_median_tau']['tau'],
                I[kind]['at_median_tau']['tau'])
        row('prefix incumbent', C['prefix_incumbent'], I['prefix_incumbent'], C['prefix_incumbent']['tau'],
            I['prefix_incumbent']['tau'])
        row('ceiling (label-optimal tau)', C['ceiling'], I['ceiling'], [x['tau_mid'] for x in C['ceiling']['fold_best']],
            I['ceiling']['exact_search']['tau_mid'])
        w('')
        for mode, M in (('cross-fitted (primary)', C), ('in-sample', I)):
            ct, vc = M['contrasts'], M['value_criterion']
            w(f"- **{mode}:** (a) full_clean - full_all {con(ct['a_full_clean_minus_full_all'])}; "
              f"(c) full_clean - random at median tau {con(ct['c_full_clean_minus_median_random'])}; "
              f"(b) full_clean above the random 95th percentile: {vc['b_above_random_p95']} "
              f"(share of draws >= full_clean {M['random']['share_of_draws_ge_clean']:.2f}). "
              f"Verdicts: strict {vc['strict']}, one-sided {vc['one_sided']}.")
            w(f"  Secondary: vs random_matched {con(ct['full_clean_minus_median_random_matched'])}; "
              f"vs random_matched_k {con(ct['full_clean_minus_median_random_matched_k'])}; "
              f"full_all - prefix {con(ct['full_all_minus_prefix_incumbent'])}; "
              f"full_clean - prefix {con(ct['full_clean_minus_prefix_incumbent'])}; "
              f"ceiling - full_all {con(ct['ceiling_minus_full_all'])}.")
        sp = {arm: I[arm]['secondary_procedure'] for arm in ('full_all', 'full_clean')}
        w(f"- In-sample, the other procedure: full_all {num(sp['full_all']['metric'])} (tau "
          f"{num(sp['full_all']['calibration']['tau'], 4)}), full_clean {num(sp['full_clean']['metric'])} "
          f"(tau {num(sp['full_clean']['calibration']['tau'], 4)}).")
        if 'prmb_convention_b' in S:
            for mode in ('cross_fitted', 'in_sample'):
                Sb = S['prmb_convention_b'][mode]
                w(f"- Convention b (sensitivity), {mode.replace('_', '-')}: full_all {num(Sb['full_all'][m])} "
                  f"(tau {taus(cal_tau(Sb['full_all']))}, opened {pct(Sb['full_all']['opened_share'])}), "
                  f"full_clean {num(Sb['full_clean'][m])} (tau {taus(cal_tau(Sb['full_clean']))}, opened "
                  f"{pct(Sb['full_clean']['opened_share'])}); full_clean - full_all {con(Sb['full_clean_minus_full_all'])}.")

    # composition: the draws do not depend on the score, so both scores must agree
    w(f"\n### {s}: composition of the selected pairs (label-using)\n")
    for mode in ('cross_fitted', 'in_sample'):
        co, cc = R['scores']['original'][mode]['composition'], R['scores']['corrected'][mode]['composition']
        assert json.dumps(co, sort_keys=True) == json.dumps(cc, sort_keys=True), 'composition differs between scores'
        w(f"{mode.replace('_', '-')} (identical for both scores):\n")
        w('| arm | pairs | parent truly clean | k <= 1 | median k/n |')
        w('|---|---|---|---|---|')
        for arm in ('full_clean', 'full_all'):
            v = co[arm]
            w(f"| {arm} | {v['n_pairs']} | {pct(v['truly_clean_share'])} | {pct(v['k_le1_share'])} | "
              f"{num(v['median_k_over_n'], 3)} |")
        for arm in CONTROLS:
            v = co[arm]
            w(f"| {arm}: median [5-95%] over draws | {co['full_clean']['n_pairs']} | "
              + ' | '.join(f"{pct(v[k]['median'])} [{pct(v[k]['p05'])}, {pct(v[k]['p95'])}]" if k != 'median_k_over_n'
                           else f"{num(v[k]['median'], 3)} [{num(v[k]['p05'], 3)}, {num(v[k]['p95'], 3)}]" for k in COMP)
              + ' |')
        w('')
    q3 = R['descriptive']['q3_contamination']
    w(f"Contamination: parent has a real error in {pct(q3['parent_wrong_share'])} of {R['n_pairs']} pairs "
      f"(V3 {pct(q3['by_family']['V3'])}, V4 {pct(q3['by_family']['V4'])}; by length quintile "
      + ', '.join(f"{k}: {pct(v)}" for k, v in q3['by_length_quintile'].items()) + '). '
      f"Child pseudo label wrong (real first error before k): {pct(q3['child_real_first_error_before_k'])}; "
      f"real first error at k {pct(q3['child_real_first_error_at_k'])}, after k {pct(q3['child_real_first_error_after_k'])}. "
      f"Oracle pairs {q3['oracle_pairs']} ({q3['oracle_pairs_by_fold'][0]} / {q3['oracle_pairs_by_fold'][1]} by fold).")

    q1, q2 = R['descriptive']['q1_distance_to_optimum'], R['descriptive']['q2_opened_share']
    w(f"\n### {s}: distance to the label optimum and opened shares\n")
    for sc in ('original', 'corrected'):
        a = q1[sc]
        w(f"- {sc}: tau* {num(a['tau_star_mid'], 4)} (plateau {num(a['tau_star_plateau'][0], 4)} - "
          f"{num(a['tau_star_plateau'][1], 4)}). In-sample "
          + '; '.join(f"{arm} tau - tau* {a['in_sample'][arm]['tau_minus_tau_star']:+.4f}, in plateau "
                      f"{a['in_sample'][arm]['within_plateau']}, regret {num(a['in_sample'][arm]['regret'])}"
                      for arm in ('prefix_incumbent', 'full_all', 'full_clean'))
          + '. Cross-fitted regret ' + ', '.join(f"{arm} {num(a['cross_fitted'][arm]['regret'])}"
                                                 for arm in ('prefix_incumbent', 'full_all', 'full_clean')) + '.')
        for mode in ('in_sample', 'cross_fitted'):
            o = q2[sc][mode]
            w(f"  - opened share, {mode.replace('_', '-')} (all / clean answers / erroneous answers): "
              + '; '.join(f"{arm} {pct(o[arm]['all'])} / {pct(o[arm]['clean'])} / {pct(o[arm]['error'])}"
                          for arm in ('prefix_incumbent', 'full_all', 'full_clean', 'ceiling')) + '.')

    w(f"\n### {s}: Stage B2\n")
    for sc in ('original', 'corrected'):
        b2 = R['stage_b2'][sc]
        if isinstance(b2, str):
            w(f"- {sc}: {b2}")
            continue
        i, c = b2['in_sample'], b2['cross_fitted']
        w(f"- {sc} ({b2['note']}): in-sample {i['pairs']} pairs, truly clean {pct(i['truly_clean_share'])}, tau1 "
          f"{num(i['stage1_tau'], 4)}, tau2 {num(i['stage2']['tau'], 4)}, {m} {num(i[m])}, opened {pct(i['opened_share'])}; "
          f"cross-fitted " + ', '.join(f"fold {f}: {x['pairs']} pairs, truly clean {pct(x['truly_clean_share'])}, tau1 "
                                       f"{num(x['stage1_tau'], 4)}, tau2 {num(x['stage2']['tau'], 4)}"
                                       for f, x in enumerate(c['folds']))
          + f"; {m} {num(c[m])}, opened {pct(c['opened_share'])}.")
print('\n'.join(out))
