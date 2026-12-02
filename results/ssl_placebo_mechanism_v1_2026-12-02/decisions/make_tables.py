"""Print the README tables from the JSON outputs (no computation beyond formatting)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / 'pb_dev_decisions.json').read_text())
e = json.loads((HERE / 'pb_dev_extra.json').read_text())
e2 = json.loads((HERE / 'pb_dev_extra2.json').read_text())
p = json.loads((HERE / 'prmb_dev_brief.json').read_text())


def f(x, n=2):
    return f'{x:+.{n}f}'


def ci(c):
    return f'[{c[0]:+.2f}, {c[1]:+.2f}]'


print('| arm | PB dev F1 | delta vs SynCal [95% CI] | rescued / lost | (a) status [CI] / (b) moved [CI] | shared with real: changed J, rescued, lost |')
print('|---|---|---|---|---|---|')
print(f"| SynCal | {d['syncal']['F1']:.3f} | - | - | - | - |")
for n in ('real_table', 'zero_table', 'noise0_zero_table', 'noise1_zero_table', 'noise2_zero_table',
          'noise0_real_table', 'noise1_real_table', 'noise2_real_table'):
    a = d['arms'][n]
    h = a['hybrid']
    dec = a['decomposition']
    if n == 'real_table':
        ov = '-'
    else:
        o = d['overlap_with_real'][n]
        ov = f"{o['changed']['jaccard']:.2f}, {o['rescued']['inter']}/43, {o['lost']['inter']}/22"
    print(f"| {n} (K={a['K']}) | {a['F1']:.3f} | {f(a['vs_syncal']['delta'])} {ci(a['vs_syncal']['ci'])} | "
          f"{dec['rescued']} / {dec['lost']} | {f(h['a_status']['delta'])} {ci(h['a_status']['ci'])} / "
          f"{f(h['b_moved']['delta'])} {ci(h['b_moved']['ci'])} | {ov} |")
print()
print('| control (matched count) | PB dev F1 | delta vs SynCal [95% CI] | (a) / (b) | note |')
print('|---|---|---|---|---|')
c = d['controls']
rows = [('global score = answer length', c['answer_length'], f"20 jitter seeds: median {c['answer_length']['delta_over_20_jitter_seeds']['median']:+.2f}"),
        ('global score = step position', c['step_position'], f"median {c['step_position']['delta_over_20_jitter_seeds']['median']:+.2f}"),
        ('global score = minus step position', c['minus_step_position'], f"median {c['minus_step_position']['delta_over_20_jitter_seeds']['median']:+.2f}"),
        ('original, length regressed out', c['original_minus_length'], ''),
        ('real arm, length regressed out', c['real_minus_length'], ''),
        ('original + length term (Spearman matched to real 0.25)', c['original_plus_length'], f"beta {c['original_plus_length']['beta_sd_units']} SD"),
        ('original, count matched per length quintile', c['stratified']['original|length_quintile'], 'reference'),
        ('real arm, count matched per length quintile', c['stratified']['real_table|length_quintile'], f"vs unstratified real {f(c['stratified']['real_table|length_quintile']['vs_unstratified_arm']['delta'])}"),
        ('real arm, count matched per subset', c['stratified']['real_table|subset'], f"vs unstratified real {f(c['stratified']['real_table|subset']['vs_unstratified_arm']['delta'])}"),
        ('real arm, count matched per subset x length', c['stratified']['real_table|subset_x_length'], ''),
        ('original, position-centered', c['original_position_centered'], ''),
        ('original + linear position trend (mean first flag matched)', c['original_plus_position_trend'], f"gamma {c['original_plus_position_trend']['gamma_sd_units']} SD"),
        ('original + step-0 penalty (step-0 first flags matched, 144)', e2['E']['original+step0_penalty'], f"delta0 {e2['E']['original+step0_penalty']['delta0_sd']} SD")]
for name, r, note in rows:
    print(f"| {name} | {r['F1']:.3f} | {f(r['vs_syncal']['delta'])} {ci(r['vs_syncal']['ci'])} | {f(r['a_part'])} / {f(r['b_part'])} | {note} |")
print()
print('noise + step-0 penalty:')
for n, r in e2['E'].items():
    print(f"  {n}: {f(r['vs_syncal']['delta'])} {ci(r['vs_syncal']['ci'])} vs real {f(r['vs_real_arm']['delta'])} {ci(r['vs_real_arm']['ci'])}")
print('real minus arm:')
for n, r in e['A_real_minus_arm'].items():
    print(f"  {n}: total {f(r['total']['delta'])} {ci(r['total']['ci'])} a {f(r['a']['delta'])} {ci(r['a']['ci'])} b {f(r['b']['delta'])} {ci(r['b']['ci'])} b share<=0 {r['b']['share_le_0']:.3f}")
print('stratified noise ranges:')
for s in ('length_quintile', 'subset', 'subset_x_length'):
    v = [c['stratified'][f'{n}|{s}']['vs_syncal']['delta'] for n in d['arms'] if n.startswith('noise')]
    print(f"  {s}: noise {min(v):+.2f} .. {max(v):+.2f}; zero {c['stratified'][f'zero_table|{s}']['vs_syncal']['delta']:+.2f}")
print('PRMB:')
for n, a in p['arms'].items():
    print(f"  {n}: {a['PRMScore']:.3f} {f(a['vs_syncal']['delta'])} {ci(a['vs_syncal']['ci'])} K {a['K']} added J {a['overlap_real']['added']['jaccard']:.2f} strat {f(a['length_stratified']['delta'])}")
