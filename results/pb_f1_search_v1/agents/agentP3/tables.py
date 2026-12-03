"""Print the result tables (markdown) from out/EVAL.json for REPORT.md."""
import json
O = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3/out/'
E = json.load(open(O + 'EVAL.json')); pb = E['processbench']['arms']; pr = E['prmbench']['arms']
f = lambda x, k=2: f'{x:.{k}f}'
ci = lambda c, k=2: f'[{c[0]:.{k}f}, {c[1]:.{k}f}]'
print('| arm | PB F1 [95% CI] | err-acc | clean-acc | 0-flag | gsm8k | math | olympiad | omnimath | PRMScore [95% CI] | PRMB 0-flag |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for a in ('RuleC', 'V1', 'V2', 'V3', 'no_gate'):
    p, q = pb[a], pr[a]; s = p['per_subset_F1']
    print(f"| {a} | {f(p['F1'])} {ci(p['F1_ci95'])} | {f(p['err_acc'])} | {f(p['clean_acc'])} | {f(p['zero_flag_share'], 3)} | "
          f"{f(s['gsm8k'])} | {f(s['math'])} | {f(s['olympiadbench'])} | {f(s['omnimath'])} | {f(q['PRMScore'])} {ci(q['PRMScore_ci95'])} | {f(q['zero_flag_share'], 3)} |")
print()
print('| variant | PB F1 - Rule C [95%] [98.33% Bonf.] | PB F1 - no gate [95%] | PRMB - Rule C [95%] [98.33% Bonf.] | PRMB - no gate [95%] | promising |')
print('|---|---|---|---|---|---|')
for a in ('V1', 'V2', 'V3'):
    p, q = pb[a], pr[a]
    print(f"| {a} | {p['vs_RuleC']['delta']:+.2f} {ci(p['vs_RuleC']['ci95'])} {ci(p['vs_RuleC']['ci9833_bonferroni'])} | {p['vs_no_gate']['delta']:+.2f} {ci(p['vs_no_gate']['ci95'])} | "
          f"{q['vs_RuleC']['delta']:+.3f} {ci(q['vs_RuleC']['ci95'], 3)} {ci(q['vs_RuleC']['ci9833_bonferroni'], 3)} | {q['vs_no_gate']['delta']:+.3f} {ci(q['vs_no_gate']['ci95'], 3)} | {E['promising'][a]} |")
