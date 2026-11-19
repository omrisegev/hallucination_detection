import json
O = 'out/'
P = json.load(open(O + 'PARITY.json')); E = json.load(open(O + 'EVAL.json')); S = json.load(open(O + 'SUPP.json'))
PS = json.load(open(O + 'PSEUDO_LABELFREE.json'))
R = dict(agent='S2', direction='synthetic matched-prefix pseudo-benchmark for choosing the flag threshold / gate',
         parity=P, n_variants=3, frozen='FROZEN.md (2026-11-19 22:19 IST, before any label of the rules)', benchmarks={})
for b in ('processbench', 'prmbench'):
    ps = PS[b]; e = E[b]; d = e['diagnostics_LABEL_USING_post_eval']
    R['benchmarks'][b] = dict(
        pseudo_benchmark={k: v for k, v in ps.items() if k != 'rules'},
        rules={k: {a: c for a, c in v.items() if a != 'pseudo_curve'} for k, v in ps['rules'].items()},
        results=e['arms'],
        synthetic_vs_real_optimum=dict(
            A=dict(synthetic_alpha=ps['rules']['A']['alpha'], real_alpha=d['real_curve_A']['real_argmax_alpha'], real_max=d['real_curve_A']['real_max']),
            B=dict(synthetic_alpha=ps['rules']['B']['alpha'], real_alpha=d['real_curve_B']['real_argmax_alpha'], real_max=d['real_curve_B']['real_max']),
            C=dict(synthetic_beta=ps['rules']['C']['beta'], real_beta=d['real_curve_C']['real_argmax_beta'], real_max=d['real_curve_C']['real_max'])),
        diagnostics_LABEL_USING_post_eval=d, supplement=S[b])
json.dump(R, open(O + 'RESULT.json', 'w'), indent=1)
print('ok')
