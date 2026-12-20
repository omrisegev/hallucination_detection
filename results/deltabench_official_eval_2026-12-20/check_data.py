"""DeltaBench long-context data soundness checks (CPU, label-free except label-consistency check 4)."""
import json, csv, ast, re, sys
import numpy as np
from tokenizers import Tokenizer
csv.field_size_limit(10**9)
U = '/mnt/user-data/uploads/hd_collection_data/'
SC = U + 'c4u_r1_inputs/crop_ares_all/scores/'
cells = {k: np.load(SC + f'SCORES_{k}_deltabench_ext.npz') for k in ('sa_qwen_prm', 'prm_qwen_prm', 'prm_qwen_prm_72b')}
A = {x['uid']: x for x in json.load(open(U + 'crop_ares_v1/inputs_text/deltabench/answers.json'))}
G = {x['uid']: x for x in json.load(open(U + 'crop_ares_v1/gold/deltabench_ext.json'))}
R = {'deltabench:' + x['id']: x for x in csv.DictReader(open('/home/user/dl/delta/Deltabench_v1.csv', encoding='utf8'))}
F = np.load(U + 'c4u_r1_inputs/crop_ares_all/full_sa_qwen_prm_deltabench_ext/bank_v3/FEATURES.npz')
tok = Tokenizer.from_file('/home/user/dl/tok/tokenizer.json')
out = {}
u = cells['sa_qwen_prm']['uids'].astype(str); n = cells['sa_qwen_prm']['nonempty_lengths']
# 1 coverage / alignment
out['n_answers'] = len(u); out['n_sections'] = int(n.sum()); out['csv_rows'] = len(R)
out['uids_same_all_cells'] = all((c['uids'].astype(str) == u).all() and (c['nonempty_lengths'] == n).all() for c in cells.values())
out['uids_same_bank'] = bool((F['uids'].astype(str) == u).all() and (np.diff(F['offsets']) == n).all())
out['all_steps_nonempty'] = bool(all(c['nonempty'].all() for c in cells.values()))
out['n_steps_eq_csv_sections'] = int(sum(len(ast.literal_eval(R[k]['sections'])) == m for k, m in zip(u, n)))
out['n_steps_eq_answers_json'] = int(sum(len(A[k]['steps']) == m for k, m in zip(u, n)))
out['all_csv_ids_covered'] = set(R) == set(u)
# finite scores
out['finite'] = {k: {f: bool(np.isfinite(c[f]).all()) for f in ('score__TELE_N16', 'score__PRMPROB') if f in c.files} for k, c in cells.items()}
out['bank_finite_share'] = float(np.isfinite(F['values']).mean())
# 2 text fidelity: step text vs official section content
def norm(s): return re.sub(r'\s+', ' ', s).strip()
exact = ws_only = 0; nl_lost = 0; nl_tot = 0
for k, m in zip(u, n):
    sec = ast.literal_eval(R[k]['sections'])
    for s, t in zip(sec, A[k]['steps']):
        c = s['content']
        exact += (c == t) or (c.strip() == t.strip()); ws_only += norm(c) == norm(t)
        nl_tot += c.count('\n'); nl_lost += max(c.count('\n') - t.count('\n'), 0)
out['text_step_exact_share'] = exact / n.sum(); out['text_step_equal_modulo_whitespace_share'] = ws_only / n.sum()
out['newlines_in_official'] = nl_tot; out['newlines_lost'] = nl_lost
# 3 length census with the reader tokenizer (answer tokens only; prompt adds the question)
L = []; QL = []
for k in u:
    st = A[k]['steps']; L.append([len(tok.encode(s).ids) for s in st]); QL.append(len(tok.encode(A[k]['question']).ids))
tot = np.array([sum(x) for x in L]); q = np.array(QL)
out['answer_tokens'] = dict(median=float(np.median(tot)), p90=float(np.percentile(tot, 90)), max=int(tot.max()))
out['answer_plus_question_tokens_max'] = int((tot + q).max())
out['n_over_4096_approx'] = int(((tot + q + 60) > 4096).sum())
out['n_over_12288_extended_ctx'] = int(((tot + q + 60) > 12288).sum())
steplen = np.concatenate([np.array(x) for x in L])
out['step_tokens'] = dict(median=float(np.median(steplen)), p10=float(np.percentile(steplen, 10)), p90=float(np.percentile(steplen, 90)), max=int(steplen.max()))
np.savez('LEN.npz', uids=u, steplen=steplen, ans_tokens=tot, q_tokens=q)
# 4 label consistency gold (ours) vs official csv
agree_err = 0; agree_union = 0
for k in u:
    e = set(ast.literal_eval(R[k]['reason_error_section_numbers'])) if R[k]['reason_error_section_numbers'] else set()
    un = set(ast.literal_eval(R[k]['reason_unuseful_section_numbers'])) | e
    ours = set((np.flatnonzero(~np.asarray(G[k]['correct'], bool)) + 1).tolist())
    agree_err += ours == e; agree_union += ours == un
out['gold_equals_csv_error_sections_share'] = agree_err / len(u); out['gold_equals_csv_union_share'] = agree_union / len(u)
json.dump(out, open('DATA_CHECKS.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(out, indent=1, default=str))
