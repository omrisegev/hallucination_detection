"""Assemble out/RESULT.json from out/EVAL.json, out/FROZEN_PARAMS.json and the label-free exploration files."""
import json
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
O = f'{WS}/agentP5/out'
E = json.load(open(f'{O}/EVAL.json')); F = json.load(open(f'{O}/FROZEN_PARAMS.json')); X7 = json.load(open(f'{O}/EXPLORE_r7_finalists.json'))
VARS = ('V1_regroup_parisi_sml', 'V2_parisi_sml', 'V3_c4u_levels_jumps')
LF = {'V1_regroup_parisi_sml': 'parisi_sml_regroup16', 'V2_parisi_sml': 'parisi_sml16', 'V3_c4u_levels_jumps': 'c4u_gap_lvl+j00'}
res = dict(agent='P5', direction='head-2 score construction', frozen_at='2026-11-22 11:25:16 IST (FROZEN.md mtime; header says 11:26)',
           parity=json.load(open(f'{O}/PARITY.json')), n_labelfree_designs_explored=49,
           variants={}, references={}, promising=E['promising'])
for b in ('processbench', 'prmbench'):
    for r in ('ruleC', 'no_gate'):
        res['references'].setdefault(r, {})[b] = {k: v for k, v in E[b]['arms'][r].items()}
for v in VARS:
    d = {}
    for b in ('processbench', 'prmbench'):
        a = E[b]['arms'][v]
        d[b] = dict(frozen=dict(beta=F[b][v]['beta'], tau=F[b][v]['tau'], pseudo_max=F[b][v]['pseudo_max'], head=F[b][v]['head']),
                    dev={k: x for k, x in a.items() if k != 'vs'}, vs=a['vs'],
                    labelfree_selection=dict(asis_boot=X7[b][LF[v]]['boot'], level_field_boot=X7[b][LF[v]]['boot_no_step0'],
                                             paired_sep_k=X7[b][LF[v]]['paired_sep_k']))
    res['variants'][v] = d
res['diagnostics_LABEL_USING_post_eval'] = {b: E[b]['diagnostics_LABEL_USING_post_eval'] for b in ('processbench', 'prmbench')}
res['compute_seconds'] = dict(eval=E['seconds'], freeze=F['seconds'], note='all scripts together ~5 min CPU; session wall ~30 min')
json.dump(res, open(f'{O}/RESULT.json', 'w'), indent=1)
print('ok', round(E['seconds']), round(F['seconds']))
