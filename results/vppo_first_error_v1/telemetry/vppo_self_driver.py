"""VPPO arm B-self (Omri, 2026-12-05 21:37 UTC): the policy Qwen3-4B-Base scores its own rollouts, teacher-forced, in
the context it wrote them. Runs the frozen cluster/run_prmbench_prm_telemetry.py --mode instruct UNCHANGED except two
module attributes patched at runtime (recipe id vppo_self_v1):
  * prompt style 'vppo_base': prompt = vppo_common.BASE_TEMPLATE with the problem, ending "Solution:\nStep 1:" exactly
    as at generation (no chat template, no BOS: the Qwen3 tokenizer adds none);
  * build_chain: the scored text is the rollout continuation itself: step 1 without its prefilled "Step 1:" marker (that
    marker is in the prompt), then each later step joined by the ORIGINAL whitespace between steps in the generated
    response (rollouts.jsonl). Variant rows (V3/V4) reuse their parent's separators; a step beyond the parent's count
    gets " ". Char spans keep the build_chain contract (step i's span excludes separators; step 1's span starts after
    the marker), so step_token_spans, the bank builders and extract_steps run unchanged.
python vppo_self_driver.py --vppo-code DIR --rollouts rollouts.jsonl --answers-files A.json [B.json ...] -- <driver args>"""
import argparse, importlib.util, json, os, sys

MARK = 'Step 1:'
BASE_TEMPLATE = None


def separators(resp, steps):
    """Whitespace between consecutive steps in the generated body ("Step 1:" + response)."""
    body, pos, bounds = MARK + resp, 0, []
    for s in steps:
        j = body.find(s, pos); assert j >= 0, 'step not found in its response'
        bounds.append((j, j + len(s))); pos = j + len(s)
    return [body[bounds[i][1]:bounds[i + 1][0]] for i in range(len(steps) - 1)]


def load_seps(rollouts, answers_files):
  global SEPS, BY_STEPS
  SEPS = {}
  for l in open(rollouts):
    r = json.loads(l)
    if r['steps'] is not None:
        SEPS[r['uid']] = separators(r['response'], r['steps'])
  BY_STEPS, n_rows = {}, 0
  for f in answers_files:
    for r in json.load(open(f)):
        BY_STEPS.setdefault(tuple(r['steps']), SEPS[r.get('source_id') or r['uid']]); n_rows += 1
  print(f'[vppo-self] separators for {len(SEPS)} rollouts, {n_rows} rows ({len(BY_STEPS)} distinct step lists)', flush=True)


def build_chain_vppo(steps, sep=None):
    steps = list(steps); assert steps[0].startswith(MARK), steps[0][:20]
    seps = BY_STEPS[tuple(steps)]
    parts = [steps[0][len(MARK):]] + steps[1:]
    text, spans = '', []
    for i, s in enumerate(parts):
        if i:
            text += seps[i - 1] if i - 1 < len(seps) else ' '
        spans.append((len(text), len(text) + len(s))); text += s
    return text, spans


def prompt_ids_factory(orig):
    def prompt_ids(tok, style, question):
        if style != 'vppo_base':
            return orig(tok, style, question)
        ids = tok(BASE_TEMPLATE.replace('{problem}', question), add_special_tokens=False).input_ids
        assert tok.bos_token_id is None or ids[:1] != [tok.bos_token_id]
        return ids
    return prompt_ids


def main():
    global BASE_TEMPLATE
    ap = argparse.ArgumentParser()
    ap.add_argument('--vppo-code', required=True); ap.add_argument('--rollouts', required=True)
    ap.add_argument('--answers-files', nargs='+', required=True)
    ap.add_argument('rest', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ['--'] else a.rest
    sys.path.insert(0, a.vppo_code)
    from vppo_common import BASE_TEMPLATE as T
    BASE_TEMPLATE = T; assert BASE_TEMPLATE.endswith(MARK)
    load_seps(a.rollouts, a.answers_files)
    spec = importlib.util.spec_from_file_location('run_prmbench_prm_telemetry', os.path.join('cluster', 'run_prmbench_prm_telemetry.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.PROMPT_STYLES = tuple(m.PROMPT_STYLES) + ('vppo_base',)
    m.standalone_prompt_ids = prompt_ids_factory(m.standalone_prompt_ids)
    m.build_chain = build_chain_vppo
    sys.argv = ['run_prmbench_prm_telemetry.py'] + rest
    m.main()


if __name__ == '__main__':
    main()
