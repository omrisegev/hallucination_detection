"""Assemble out/RESULT.json from PARITY, label-free rule info, label-free supplements and the frozen evaluation."""
import json
O = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3/out/'
J = lambda n: json.load(open(O + n))
P, LF, E, BT = J('PARITY.json'), J('RULES_P3_LABELFREE.json'), J('EVAL.json'), J('LF_PARAM_BOOT.json')
R = dict(agent='P3', direction='Fusing the two heads, and the answer score, into the decision', parity=P,
         frozen='FROZEN.md (2026-11-22 11:40 IST, before any label of the variants was read)', n_variants=3,
         variants=dict(V1='INTER: flags = GAP(s0) & GAP(sg) & (sg > tauI); tauI by Rule C pseudo procedure on these candidates',
                       V2='IB: open/close = Rule C; flags = INTER kept flags | earliest GAP(s0) flag of each Rule-C-open answer',
                       V3='IB-MEAN: open iff mean of sg over GAP(s0) flags > tmean (pseudo-calibrated); flags = (INTER kept | earliest GAP flag) in open answers'),
         label_free=dict(rules=LF, parameter_bootstrap_parent_clusters=BT,
                         explorations={n: J(n) for n in ('E1_EXPLORE.json', 'E3_EXPLORE.json', 'E4_EXPLORE.json', 'E6_EXPLORE.json', 'E7_INTER.json',
                                                         'E8_EXPLORE.json', 'E9_FULLCHILD.json', 'E10_B1LOC.json', 'E11_RECT.json', 'E13_CAND.json',
                                                         'E14_C_FINE.json', 'E15_BHYB.json', 'E17_IBAGG.json')}),
         evaluation=E, promising=E['promising'],
         n_label_free_designs_explored=dict(structures=36, configurations_incl_weight_grid_points=95),
         self_supervision='matched-prefix V3/V4 pseudo-benchmark of Rule C (agentS2 pseudo.py) for every threshold and design choice; '
                          'label-free cross-checks: full synthetic children (exact-k hit, parent clean before k) and channel profiles at moved steps',
         compute=dict(cpu_minutes_total_approx=9, eval_seconds=E['seconds'], wall_clock='2026-11-22 11:03-11:50 IST'),
         report_md='not written: the harness blocks report .md files for subagents; numbers here and in EVAL.json, rules in FROZEN.md')
json.dump(R, open(O + 'RESULT.json', 'w'), indent=1)
print('ok')
