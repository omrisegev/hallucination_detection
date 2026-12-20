"""RC_RUNBOOK section 3: CPU gates of the ReTraceQA telemetry run, one tokenizer per call. No label is read.

  python cpu_gates.py --answers inputs/answers.json --tokenizer <snapshot or tokenizer dir> --reader NAME --out GATE_<reader>.json

G-prompt  standalone_prompt_ids(tok, 'chat_system', question, system) of the driver builds for every row (the driver's own
          function, imported unchanged); BOS state and prompt lengths are recorded.
G-align   build_chain + step_token_spans + assert_alignment(strict=False) on every row, as the driver does; reports rows with
          problems (mismatch), unmapped steps, coverage, and boundary tokens that carry whitespace of the separator.
G-digit   the bank's digit_token_ids.resolve_digit_ids(tokenizer.json) (ten single-character '0'..'9' tokens); also how the
          tokenizer splits the digits of the ReTraceQA steps (share of digit characters inside multi-digit tokens).
Exit 0 = all three PASS; 3 = a gate failed (the JSON says which).
"""
import argparse, json, os, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'cluster'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', required=True); ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--reader', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import transformers
    from transformers import AutoTokenizer
    from spectral_utils.prmbench import build_chain, step_token_spans, assert_alignment
    from spectral_utils import digit_token_ids as DT
    from run_prmbench_prm_telemetry import standalone_prompt_ids   # the driver's function, unchanged
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = json.load(open(a.answers))
    R = dict(reader=a.reader, tokenizer=str(a.tokenizer), transformers=transformers.__version__, n_rows=len(rows))

    # G-prompt
    errs, lens, first = [], [], Counter()
    for r in rows:
        try:
            ids = standalone_prompt_ids(tok, 'chat_system', r['question'], r['system'])
            lens.append(len(ids)); first[ids[0] == tok.bos_token_id] += 1
        except Exception as e:
            errs.append(dict(uid=r['uid'], error=repr(e)[:200]))
    ex = rows[0]
    # pinned date (driver CHAT_SYSTEM_DATE): does it change the prompt of this template? (Llama yes, Qwen/Phi must not)
    plain = [tok(tok.apply_chat_template([{'role': 'system', 'content': r['system']}, {'role': 'user', 'content': r['question']}],
                                         tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids for r in rows[:50]]
    pinned = [standalone_prompt_ids(tok, 'chat_system', r['question'], r['system']) for r in rows[:50]]
    date_changes = sum(a != b for a, b in zip(plain, pinned))
    R['G_prompt'] = dict(pass_=not errs, n_errors=len(errs), errors=errs[:3], bos_token_id=tok.bos_token_id,
                         rows_starting_with_bos=first[True], rows_without_bos=first[False],
                         prompt_tokens_min=min(lens, default=None), prompt_tokens_max=max(lens, default=None),
                         date_string_changes_prompt_of_first50=date_changes,
                         example=tok.decode(standalone_prompt_ids(tok, 'chat_system', ex['question'], ex['system']))[:600])

    # G-align
    n_prob, n_unmapped, cov, ws_lead, n_tok, examples = 0, 0, [], 0, [], []
    for r in rows:
        text, cs = build_chain(r['steps'])
        ids, spans = step_token_spans(tok, text, cs)
        d = assert_alignment(ids, spans, r['steps'], strict=False)
        n_tok.append(len(ids)); cov.append(d['token_coverage'])
        if d['problems']:
            n_prob += 1
            if len(examples) < 3: examples.append(dict(uid=r['uid'], problems=d['problems']))
        n_unmapped += d['n_unmapped_steps']
        for sp in spans[1:]:          # first token of step k>0 starts with separator whitespace (merged '\n\n' + text)
            if sp is not None and tok.decode([ids[sp[0]]])[:1].isspace(): ws_lead += 1
    import numpy as np
    R['G_align'] = dict(pass_=n_prob == 0 and n_unmapped == 0, rows_with_problems=n_prob, unmapped_steps=n_unmapped,
                        problem_examples=examples, coverage_min=float(np.min(cov)), coverage_median=float(np.median(cov)),
                        steps_whose_first_token_starts_with_whitespace=ws_lead,
                        chain_tokens_median=float(np.median(n_tok)), chain_tokens_max=int(np.max(n_tok)))

    # G-digit
    tj = Path(a.tokenizer) / 'tokenizer.json'
    try:
        ids, rec = DT.resolve_digit_ids(tj)
        g = dict(pass_=True, **rec)
    except Exception as e:
        g = dict(pass_=False, error=repr(e)[:300])
    dig_chars = multi = 0; tok_len = Counter()
    for r in rows:
        for s in r['steps']:
            for t in tok.convert_ids_to_tokens(tok(s, add_special_tokens=False).input_ids):
                t = t.lstrip('Ġ ')
                if t.isdigit() and t.isascii():
                    dig_chars += len(t); tok_len[len(t)] += 1
                    if len(t) > 1: multi += len(t)
    g.update(digit_chars_in_steps=dig_chars, share_of_digit_chars_in_multi_digit_tokens=round(multi / max(1, dig_chars), 4),
             digit_token_lengths=dict(sorted(tok_len.items())))
    R['G_digit'] = g
    R['ALL_PASS'] = all(R[k]['pass_'] for k in ('G_prompt', 'G_align', 'G_digit'))
    Path(a.out).write_text(json.dumps(R, indent=1))
    print(a.reader, 'GATES', 'PASS' if R['ALL_PASS'] else 'FAIL',
          json.dumps({k: {kk: vv for kk, vv in R[k].items() if kk in ('pass_', 'n_errors', 'rows_with_problems', 'unmapped_steps',
                      'rows_without_bos', 'error', 'share_of_digit_chars_in_multi_digit_tokens', 'digit_ids', 'coverage_min')}
                      for k in ('G_prompt', 'G_align', 'G_digit')}), flush=True)
    sys.exit(0 if R['ALL_PASS'] else 3)


if __name__ == '__main__':
    main()
