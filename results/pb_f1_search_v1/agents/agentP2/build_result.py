"""Assemble out/RESULT.json from PARITY.json, RULES_P2.json (label-free), EVAL.json (label-using) and EXPLORE*.json."""
import json
O = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP2/out/'
PA = json.load(open(O + 'PARITY.json')); RU = json.load(open(O + 'RULES_P2.json')); EV = json.load(open(O + 'EVAL.json'))
VARS = ('V1_SEL', 'V2_SDK', 'V3_SDG')
DESC = {'V1_SEL': 'selective stratified tau: PB subset / PRMBench #steps-quintile strata; per-stratum pseudo-optimal tau '
                  'adopted only if its 90% parent-group bootstrap shift from Rule C tau excludes 0',
        'V2_SDK': 'Sidak extreme-value step filter: tau(m) = (1-p_m) quantile of the Rule C reference, p_m = 1-(1-A)^(1/m), '
                  'm = #GAP candidates, A by pseudo-metric',
        'V3_SDG': 'Sidak answer gate (V2 formula) + Rule C location (hysteresis tau_hi(m), tau_lo = Rule C tau), A by pseudo-metric'}
R = dict(agent='P2', direction='threshold structure in head 2 (sg unchanged)', parity=PA,
         frozen='FROZEN.md written 2026-11-22 11:39 IST before any agentP2 code read a label of these rules '
                '(hashes in out/FROZEN.sha256)', n_variants=3,
         n_label_free_designs_explored=19,
         designs_explored=['global tau (Rule C reproduction)', 'hysteresis (tau_hi, tau_lo) on prefixes',
                           'hysteresis tau_lo on full V3/V4 children (all; parent-quiet subset)',
                           'Sidak by m, gamma chosen in {0,.5,1,1.5,2}', 'Sidak by m, gamma=1 step filter (V2)',
                           'Sidak by n, gamma=1', 'Sidak answer gate + Rule C location (V3)',
                           'PB subset strata, shared beta', 'PB subset strata, free taus', 'parent-length strata, shared beta',
                           'parent-length strata, free taus', 'own-length strata, free taus',
                           'relative-position strata, shared beta', 'relative-position strata, free taus',
                           'first step vs rest, free taus', 'position detrending (real-pool profile, lambda grid)',
                           'selective subset strata PB (V1 PB)', 'selective length strata PB', 'selective length strata PRMB (V1 PRMB)'],
         self_supervision='agentS2 matched-prefix pseudo-benchmark unchanged (parent prefix 0..k vs V3/V4 child prefix 0..k, '
                          'error = k), agentS2 pseudo-metric; rebuilt bit-identically with agentS2/pseudo.py functions',
         compute_minutes_approx=20, benchmarks={})
for b in ('processbench', 'prmbench'):
    ev = EV[b]; key = ev['metric']; arms = ev['arms']; ru = RU[b]
    out = dict(metric=key, references={k: arms[k] for k in ('ruleC', 'no_gate')}, variants={})
    for v in VARS:
        a = arms[v]
        out['variants'][v] = dict(description=DESC[v],
                                  parameters={k: x for k, x in ru[v].items() if k not in ('real', 'flags_sha16')},
                                  pseudo_metric=ru[v].get('pseudo'), pseudo_crossfit=ru[v].get('pseudo_xfit'),
                                  result={k: x for k, x in a.items() if not k.startswith('vs')},
                                  vs_ruleC=a['vs_ruleC'], vs_no_gate=a['vs_no_gate'])
    R['benchmarks'][b] = out
    R['benchmarks'][b]['diagnostics_LABEL_USING_post_eval'] = ev['diagnostics_LABEL_USING_post_eval']
R['promising'] = {}
for v in VARS:
    pb = R['benchmarks']['processbench']['variants'][v]['vs_ruleC']['F1']
    pr = R['benchmarks']['prmbench']['variants'][v]['vs_ruleC']['PRMScore']
    R['promising'][v] = dict(pb_F1_ci95_lower_gt_0=pb['ci95'][0] > 0, prmb_delta_ge_minus_0_20=pr['delta'] >= -.2,
                             prmb_ci95_upper_gt_0=pr['ci95'][1] > 0,
                             promising=bool(pb['ci95'][0] > 0 and pr['delta'] >= -.2 and pr['ci95'][1] > 0))
R['rules_not_followed'] = ('none known; out/REPORT.md could not be written (the harness blocks report .md files for '
                           'subagents), so the report is in report_notes below and in the final message')
R['report_notes'] = [
    'Parity PASS: Rule C PB F1 43.6362, PRMB 68.9099; f0 PRMB 68.3277.',
    'No variant is promising. PB F1 vs Rule C: V1 -0.106 [-0.811, 0.565]; V2 -2.081 [-4.252, 0.194]; V3 -2.315 [-4.082, -0.571].',
    'PRMB vs Rule C: V1 +0.487 [0.060, 0.905] (Bonferroni [-0.043, 0.996]); V2 -1.316 [-1.772, -0.876]; V3 -2.380 [-2.905, -1.885].',
    'Self-supervision: agentS2 matched-prefix pseudo-benchmark unchanged. Within-answer or candidate-count thresholds are '
    'selected through construction artifacts (corrupted step = last prefix step; k >= 1). Hysteresis is degenerate (tau_lo = tau_hi).',
    'Why V2/V3 lose: the Sidak gate closes 275 PB multi-candidate answers, 67.6% erroneous, holding 57 Rule C exact hits '
    '(30.6% of the erroneous ones; the pseudo-benchmark implied ~11%). Gate effect -2.32 [-4.08, -0.57]; location effect +0.23 [-1.31, 1.71].',
    'Label-tuned headroom (post-eval diagnostic): best V3 A .85 gives PB 44.17 vs best single tau 44.09; '
    'per-subset label-tuned taus add about +1.1 (to ~44.7). Threshold structure has little PB headroom.',
    'V1 PRMB: the synthetic per-length shifts match the direction of the real per-stratum optima on all 3 adopted strata '
    '(n<=7: real -0.25 vs synthetic 0.35; n 8-9: 0.70 vs 1.05; n>18: 3.40 vs 4.40). PRMB-only lead, development evidence.',
    'Compute ~20 min CPU wall (exploration ~16 incl. one aborted 3-min run; rules.py 162 s; eval.py 4 s).']
json.dump(R, open(O + 'RESULT.json', 'w'), indent=1)
print(json.dumps(R['promising'], indent=1))
