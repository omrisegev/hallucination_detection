"""Assemble out/RESULT.json from PARITY, CANDIDATES (label-free), EXPLORE1-3 (label-free) and EVAL (label-using)."""
import json
O = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP4/out/'
P = json.load(open(O + 'PARITY.json')); C = json.load(open(O + 'CANDIDATES_LABELFREE.json')); E = json.load(open(O + 'EVAL.json'))
EX = {s: json.load(open(O + f'{s}_LABELFREE.json')) for s in ('EXPLORE1', 'EXPLORE2', 'EXPLORE3')}
designs = {}
for b in ('processbench', 'prmbench'):
    names = set()
    for s, J in EX.items():
        rows = J[b] if isinstance(J[b], list) else J[b]['rows']
        names |= {r['design'].replace('RuleC (k, all, official)', 'RuleC').replace('length-matched (global strata)', 'length-matched weights (all)') for r in rows}
    names |= {'V3 frozen config (PB within-subset length / PRMB length + wrong-only)'} if b == 'prmbench' else set()
    designs[b] = sorted(names)
DESC = {'V1': 'BAG: Rule C pseudo-benchmark unchanged; tau = median of 500 group-bootstrap pseudo-argmax taus',
        'V2': 'BAG+LEN: V1 + pair weights matching prefix length to the real #steps quintile distribution',
        'V3': 'BAG+LEN+OS: V2 + official structure (PB: length strata within subset; PRMBench: PRMScore on pseudo-wrong prefixes only)'}
pb, pr = E['benchmarks']['processbench'], E['benchmarks']['prmbench']
V = {}
for v in ('V1', 'V2', 'V3'):
    a, c = pb['arms'][v], pr['arms'][v]
    V[v] = dict(description=DESC[v],
                label_free=dict(processbench=C['processbench'][v], prmbench=C['prmbench'][v]),
                processbench=dict(F1=a['F1'], F1_ci95=a['F1_ci'], per_subset=a['per_subset'], err_acc=a['err_acc'], clean_acc=a['clean_acc'],
                                  SLA=a['SLA'], zero_flag_share=a['zero_flag_share'], kept_gap_flag_share=a['kept_gap_flag_share'],
                                  vs_ruleC=a['vs']['ruleC'], vs_no_gate=a['vs']['no_gate']),
                prmbench=dict(PRMScore=c['PRMScore'], PRMScore_ci95=c['PRMScore_ci'], zero_flag_share=c['zero_flag_share'],
                              kept_gap_flag_share=c['kept_gap_flag_share'], flag_rate=c['flag_rate'],
                              vs_ruleC=c['vs']['ruleC'], vs_no_gate=c['vs']['no_gate']),
                promising=E['promising'][v])
secs = dict(parity=2.7, build=14.0, check_repro=3.0, explore1=24.2, explore2=13.3, explore3=12.7, candidates=16.3, eval=round(E['seconds'], 1))
R = dict(agent='P4', direction='The synthetic pseudo-benchmark itself (calibration source of Rule C single tau)',
         parity=P, frozen='FROZEN.md, 2026-11-22 11:19 IST, before any label of the variants was read', n_variants=3,
         self_supervision=('Matched-prefix pairs from dev V3 (last number of step k +-1) and V4 (step k from another answer to the same question) '
                           'children: parent steps 0..k = pseudo-clean, child steps 0..k = pseudo-wrong with first error k (PB 2,111 pairs, PRMBench 6,907). '
                           'Transfer argument: the gate decides, from head-2 levels of GAP-flagged steps, whether an answer/step looks like a corrupted '
                           'one; pseudo pairs are real dev text with a known corruption point, scored by the frozen pipeline. Designs differ only in '
                           'which pairs, which weights and which pseudo-metric choose tau.'),
         variants=V,
         references=dict(processbench={k: pb['arms'][k] for k in ('ruleC', 'no_gate')}, prmbench={k: pr['arms'][k] for k in ('ruleC', 'no_gate')}),
         designs_explored=dict(n_configurations_processbench=len(designs['processbench']), n_configurations_prmbench=len(designs['prmbench']),
                               note='pseudo-benchmark configurations (designs and diagnostic sub-populations), each with a point tau and a '
                                    '200-draw bootstrap-median tau; 3 frozen', names=designs),
         diagnostics_LABEL_USING_post_eval=dict(processbench=pb['diagnostics_LABEL_USING_post_eval'], prmbench=pr['diagnostics_LABEL_USING_post_eval']),
         compute_seconds=dict(secs, total=round(sum(secs.values()), 1)),
         rules_not_followed=[],
         disclosures=['The brief disclosed the real single-tau optimum (beta .46 PB / .51 PRMBench of Rule C reference); with the reference '
                      'quartiles printed by a label-free diagnostic this allowed a rough inference of the real optimum tau. Noticed after PLAN.md '
                      '(11:11) fixed the nested design and after the candidate taus were computed (11:17); variants not changed afterwards.',
                      'PLAN.md tie-break (lowest bootstrap SD among implementations of one principle) was applied to the reweighting '
                      'implementations only; prefix extensions (k+1..full) were classed as a separate principle (prefix choice). Stated in FROZEN.md.'])
json.dump(R, open(O + 'RESULT.json', 'w'), indent=1)
print('ok', R['compute_seconds'], {b: len(d) for b, d in designs.items()})
