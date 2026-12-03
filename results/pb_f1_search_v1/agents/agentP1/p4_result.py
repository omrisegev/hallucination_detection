"""Assemble out/RESULT.json from out/EVAL.json, out/RULES_P1_LABELFREE.json and out/PARITY.json (no new computation)."""
import json
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
O = f'{WS}/agentP1/out'
E = json.load(open(f'{O}/EVAL.json')); LF = json.load(open(f'{O}/RULES_P1_LABELFREE.json')); PA = json.load(open(f'{O}/PARITY.json'))
RULE = {'V1_CPG': 'Head-2 change-point back-off, guarded: t* = single mean-shift change point of sg over the whole answer; '
                  'report t* if t* < C0 and sg[t*] > tau (Rule C tau), else C0.',
        'V2_CPP': 'Onset of the head-1 rise reaching C0: change point of s0 inside steps 0..C0 (C0 = 0 -> 0).',
        'V3_MIN': 'min(V1, V2).'}
SUBS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')


def pb_block(a):
    d = dict(F1=a['F1'], F1_ci95=a['F1_ci'], per_subset_F1={s: a['per_subset'][s]['F1'] for s in SUBS},
             err_acc=a['err_acc'], err_acc_ci95=a['err_acc_ci'], clean_acc=a['clean_acc'], zero_flag_share=a['zero_flag_share'])
    if 'vs' in a:
        for ref in ('rule_C', 'no_gate'):
            v = a['vs'][ref]
            d[f'vs_{ref}'] = dict(F1=dict(delta=v['F1']['delta'], ci95=v['F1']['ci'], ci_bonferroni_9833=v['F1']['bonferroni_9833']),
                                  err_acc=dict(delta=v['err_acc']['delta'], ci95=v['err_acc']['ci'], ci_bonferroni_9833=v['err_acc']['bonferroni_9833']),
                                  clean_acc_delta=v['clean_acc']['delta'], per_subset_F1_delta=v['per_subset_F1'])
    return d


def prm_block(a):
    d = dict(PRMScore=a['PRMScore'], PRMScore_ci95=a['PRMScore_ci'], zero_flag_share=a['zero_flag_share'], flag_rate=a['flag_rate'])
    if 'vs' in a:
        for ref in ('rule_C', 'no_gate'):
            v = a['vs'][ref]['PRMScore']
            d[f'vs_{ref}'] = dict(delta=v['delta'], ci95=v['ci'], ci_bonferroni_9833=v['bonferroni_9833'])
    return d


R = dict(agent='P1', direction='Location: which step to report', frozen_at='2026-11-22 11:19 IST (FROZEN.md)',
         parity=dict(PASS=PA['PASS'], pb_F1_flagsC=PA['pb']['F1_flagsC'], prmb_flagsC=PA['prmb']['PRMScore_flagsC'], prmb_f0=PA['prmb']['PRMScore_f0']),
         open_closed_decision='identical to Rule C for every answer (clean-acc and 0-flag share unchanged by construction)',
         flag_set='Rule C kept flags plus the reported step r (r <= C0, nothing removed); PB prediction = r',
         variants={}, references={})
for v in ('V1_CPG', 'V2_CPP', 'V3_MIN'):
    R['variants'][v] = dict(rule=RULE[v], processbench=pb_block(E['processbench']['arms'][v]), prmbench=prm_block(E['prmbench']['arms'][v]),
                            promising=E['promising'][v],
                            real_dev_changed_share_of_open=dict(processbench=LF['processbench']['real'][v]['changed_share_of_open'],
                                                                prmbench=LF['prmbench']['real'][v]['changed_share_of_open']),
                            added_flags=dict(processbench=LF['processbench']['real'][v]['added_flags'], prmbench=LF['prmbench']['real'][v]['added_flags']))
for ref in ('rule_C', 'no_gate'):
    R['references'][ref] = dict(processbench=pb_block(E['processbench']['arms'][ref]), prmbench=prm_block(E['prmbench']['arms'][ref]))
R['any_promising'] = any(E['promising'][v]['promising'] for v in R['variants'])
R['label_free_designs_explored'] = 92
R['self_supervision'] = ('Dev V3/V4 children (full answers, step k corrupted), scored by the real-answer pipeline and Rule C gate; '
                         'target = exact hit of k among opened children, in four parent filters against the parent\'s own earlier '
                         'errors (none / no GAP flag before k / no kept flag before k / parent closed) and as child-minus-parent '
                         'hit difference. Transfer argument: real first errors are a jump that starts a raised level, so the onset '
                         '(change point) of the rise should point back to the first error when Rule C\'s earliest kept flag is later.')
R['synthetic_evidence'] = {b: {V: LF[b]['synthetic'][V]['cells'] for V in ('V3', 'V4')} for b in ('processbench', 'prmbench')}
R['diagnostics_LABEL_USING_post_eval'] = {b: E[b]['diagnostics_LABEL_USING_post_eval'] for b in ('processbench', 'prmbench')}
R['compute'] = dict(script_seconds=dict(parity=2.5, e1=6.3, e2=11.7, e3=6.3, e4=4.6, e5=4.8, rules=4.5, eval=2.7),
                    total_script_seconds=43.4, note='single process, CPU; plus ~1-2 s interpreter start per run; well under 2 minutes in all')
R['rules_not_followed'] = ['out/REPORT.md was not written: the agent harness refused creation of a report .md file by a subagent; '
                           'the report content was returned to the caller in the final message, and all numbers are in this file.']
R['summary'] = ('No variant is promising. All keep Rule C open/closed decisions and move the report earlier to the onset of the rise. '
                'Best: V1 CPG, PB F1 +0.7636 [-0.302, 1.919] (err-acc +1.07, clean-acc unchanged), PRMBench +0.2610 [0.088, 0.424]. '
                'V2 CPP PB +0.0286 [-1.227, 1.358], PRMB +0.3270 [0.068, 0.585]; V3 MIN PB +0.1997 [-1.281, 1.701], PRMB +0.2292 [-0.050, 0.500]. '
                'Synthetic evidence got the sign right but over-stated size and mis-ranked the three (guarded V1 transferred best). '
                'Headroom: 33.2% of opened wrong PB answers have Rule C report after the gold first error (D1).')
json.dump(R, open(f'{O}/RESULT.json', 'w'), indent=1)
print('ok', R['any_promising'])
