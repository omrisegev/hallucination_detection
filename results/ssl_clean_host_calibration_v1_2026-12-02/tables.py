"""Print the README tables from RESULT.json (no computation beyond formatting)."""
import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parent / 'RESULT.json').read_text())


def ci(d):
    return f"{d['delta']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def tau_str(c):
    if isinstance(c, list):
        return ' / '.join(f"{x['tau']:.3f}" for x in c)
    return f"{c['tau']:.3f}"


for bench, B in R['benchmarks'].items():
    m = 'F1' if bench == 'processbench' else 'PRMScore'
    for sc, S in B['scores'].items():
        I, C = S['in_sample'], S['cross_fitted']
        print(f"\n#### {bench} - {sc} score ({S['procedure']})\n")
        cols = '| arm | pairs | tau (in-sample; cross-fit fold0 / fold1) | dev in-sample | cross-fitted | delta vs all in-sample [95% CI] | delta vs all cross-fitted [95% CI] | opened in-sample / cross-fit |'
        if bench == 'processbench':
            cols = cols + ' exact / clean (in-sample) |'
        print(cols); print('|' + '---|' * (cols.count('|') - 1))
        for arm in ('all', 'clean_prefix', 'clean_answer'):
            i, c = I[arm], C[arm]
            row = (f"| {arm} | {i['calibration']['n_pairs']} | {tau_str(i['calibration'])}; {tau_str(c['calibration'])} | "
                   f"{i[m]:.2f} | {c[m]:.2f} | {ci(i['delta_vs_ref']) if 'delta_vs_ref' in i else '-'} | "
                   f"{ci(c['delta_vs_ref']) if 'delta_vs_ref' in c else '-'} | {100 * i['opened_share']:.1f}% / {100 * c['opened_share']:.1f}% |")
            if bench == 'processbench':
                row += f" {i['exact']} / {i['clean']} |"
            print(row)
        for arm in ('random', 'random_matched'):
            i, c = I[arm], C[arm]
            mi, mc = i['metric'], c['metric']
            row = (f"| {arm} (50 draws; median [5-95%]) | {i['pairs']} | {i['tau']['median']:.3f} [{i['tau']['p05']:.3f}, {i['tau']['p95']:.3f}] | "
                   f"{mi['median']:.2f} [{mi['p05']:.2f}, {mi['p95']:.2f}] | {mc['median']:.2f} [{mc['p05']:.2f}, {mc['p95']:.2f}] | "
                   f"at median tau {ci(i['at_median_tau']['delta_vs_ref'])} | at median tau {ci(c['at_median_tau']['delta_vs_ref'])} | "
                   f"{100 * i['opened_share']['median']:.1f}% / {100 * c['opened_share']['median']:.1f}% |")
            if bench == 'processbench':
                row += f" {i['at_median_tau']['exact']} / {i['at_median_tau']['clean']} |"
            print(row)
        i, c = I['ceiling'], C['ceiling']
        row = (f"| ceiling (label-chosen tau) | - | {i['exact_search']['tau_mid']:.3f}; " +
               ' / '.join(f"{x['tau_mid']:.3f}" for x in c['fold_best']) +
               f" | {i[m]:.2f} | {c[m]:.2f} | {ci(i['delta_vs_ref'])} | {ci(c['delta_vs_ref'])} | "
               f"{100 * i['opened_share']:.1f}% / {100 * c['opened_share']:.1f}% |")
        if bench == 'processbench':
            row += f" {i['exact']} / {i['clean']} |"
        print(row)
        print(f"\nclean_prefix minus random (at the median random tau): in-sample {ci(I['random']['at_median_tau']['clean_prefix_minus_this'])}, "
              f"cross-fitted {ci(C['random']['at_median_tau']['clean_prefix_minus_this'])}; "
              f"share of random draws >= clean_prefix: in-sample {I['random']['share_of_draws_with_metric_ge_clean_prefix']:.2f}, "
              f"cross-fitted {C['random']['share_of_draws_with_metric_ge_clean_prefix']:.2f}.")
        print(f"clean_prefix minus length/subset/family-matched random: in-sample {ci(I['random_matched']['at_median_tau']['clean_prefix_minus_this'])}, "
              f"cross-fitted {ci(C['random_matched']['at_median_tau']['clean_prefix_minus_this'])}.")
        print(f"beta-grid ceiling: beta {i['beta_grid']['beta']:.2f}, tau {i['beta_grid']['tau']:.3f}, {i['beta_grid']['value']:.2f}. "
              f"Secondary procedure (in-sample): " + '; '.join(
                  f"{a} tau {v['calibration']['tau']:.3f} -> {v['metric']:.2f} (opened {100 * v['opened_share']:.1f}%)"
                  for a, v in S['secondary_procedure_in_sample'].items()))

    print(f"\n#### {bench} - label-free host rules (stage 1 = each score's own all-pairs calibration)\n")
    print('| rule | pairs (original stage 1) | truly clean share | pairs (corrected stage 1) | truly clean share |')
    print('|---|---|---|---|---|')
    o, c = B['scores']['original']['label_free_rules'], B['scores']['corrected']['label_free_rules']
    for rule in ('(all pairs)', '(i) first stage-1 flag after k or none', '(ii) first GAP flag after k (variant B)',
                 '(iii) no stage-1 flag', '(iv) parent max score in lowest third'):
        print(f"| {rule} | {o[rule]['pairs']} | {100 * o[rule]['clean_prefix_share']:.1f}% | {c[rule]['pairs']} | {100 * c[rule]['clean_prefix_share']:.1f}% |")
    for sc in ('original', 'corrected'):
        F = B['scores'][sc]['rule_i_first_feasibility_look']; i, x = F['in_sample'], F['cross_fitted']
        print(f"\nRule (i) first feasibility look, {sc}: stage-2 tau {i['stage2_calibration']['tau']:.3f} on {i['stage2_calibration']['n_pairs']} pairs -> "
              f"{i[m]:.2f} in-sample ({ci(i['delta_vs_ref'])} vs all; opened {100 * i['opened_share']:.1f}%), "
              f"{x[m]:.2f} cross-fitted ({ci(x['delta_vs_ref'])}; opened {100 * x['opened_share']:.1f}%).")

    print(f"\n#### {bench} - over-opening diagnostic\n")
    for sc in ('original', 'corrected'):
        D = B['scores'][sc]['over_opening_diagnostic']
        for arm in ('all', 'clean_prefix'):
            d = D[arm]; cp = d['clean_parent_pairs']
            print(f"- {sc}, tau_{arm} {d['tau']:.3f}: real opened clean {100 * d['real_opened_share_clean_answers']:.1f}% / error "
                  f"{100 * d['real_opened_share_error_answers']:.1f}%; pseudo-clean opened all {100 * d['pseudo_opened_share_clean_prefixes_all']:.1f}%, "
                  f"truly clean {100 * d['pseudo_opened_share_clean_prefixes_truly_clean']:.1f}%, contaminated "
                  f"{100 * d['pseudo_opened_share_clean_prefixes_contaminated']:.1f}%, pseudo-wrong {100 * d['pseudo_opened_share_wrong_prefixes']:.1f}%; "
                  f"clean-parent pairs (n={cp['n']}): A {100 * cp['A_reprocessed_prefix_opened']:.1f}%, B {100 * cp['B_real_scores_steps_0_to_k_opened']:.1f}%, "
                  f"C {100 * cp['C_real_full_answer_opened']:.1f}%")
        q = D['quantiles_of_max_over_GAP_flags']
        print(f"  - {sc} medians of max over GAP flags: truly clean prefixes {q['pseudo_clean_truly_clean'][2]:.2f}, contaminated prefixes "
              f"{q['pseudo_clean_contaminated'][2]:.2f}, clean-parent prefix A {q['clean_parent_prefix_reprocessed_A'][2]:.2f}, B "
              f"{q['clean_parent_real_steps_0_to_k_B'][2]:.2f}, C {q['clean_parent_full_answer_C'][2]:.2f}, real clean answers "
              f"{q['real_clean_answers'][2]:.2f}, real error answers {q['real_error_answers'][2]:.2f}; mean steps {D['mean_steps']}")
