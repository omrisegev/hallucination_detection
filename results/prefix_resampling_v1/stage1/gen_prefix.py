"""Stage 1: K continuations from each prefix P_t (PREREG.md + amendments A1/A2). Label-free: the input JSONL has no labels.

Prompt (A2): the exact telemetry prompt of the G cell (run_prmbench_prm_telemetry.py --mode instruct --prompt-style
qwen_cot_chat): chat template, system = "Please reason step by step, and put your final answer within \\boxed{}.",
user = problem, assistant turn open. Prefix = "\\n\\n".join(steps[:t]) + "\\n\\n" (t > 0), tokenized without special
tokens and appended to the prompt ids (same token concatenation as the telemetry pass).

  python gen_prefix.py --input gen_input_pbdev.jsonl --model <dir> --out <dir> [--shard i --n-shards n] [--limit N]

Outputs <out>/shard_<i>.pkl: {'a_orig': {uid: {...}}, 'gen': {(uid, t): {...}}, 'meta': {...}}; checkpoint + resume;
SIGTERM -> checkpoint -> exit 85.
"""
import argparse, hashlib, json, os, pickle, signal, sys, time
from pathlib import Path

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
K, TEMP, TOP_P, SEED0, MAX_NEW, CTX = 8, 0.7, 0.95, 20261219, 2048, 4096
AORIG_SUFFIX = "\n\nTherefore, the final answer is $\\boxed{"
STOP = {'flag': False}
signal.signal(signal.SIGTERM, lambda *a: STOP.update(flag=True))


def extract_boxed(text):
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    return balanced(text[start + len("\\boxed{"):])


def balanced(s):
    depth, out = 1, []
    for c in s:
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return "".join(out)
        out.append(c)
    return None


def seed_of(uid, t):
    return SEED0 + int(hashlib.sha256(f"{uid}|{t}".encode()).hexdigest()[:8], 16)


def prompt_ids(tok, problem):
    p = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem}],
                                tokenize=False, add_generation_prompt=True)
    return tok(p).input_ids


def prefix_ids(tok, steps, t):
    if t == 0:
        return []
    return tok("\n\n".join(steps[:t]) + "\n\n", add_special_tokens=False).input_ids


def save_atomic(obj, path):
    tmp = str(path) + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--n-shards', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--gpu-mem', type=float, default=0.90)
    ap.add_argument('--no-prefix-cache', action='store_true'); ap.add_argument('--eager', action='store_true')
    ap.add_argument('--attn-backend', default=None, help='e.g. FLASH_ATTN, FLASHINFER, TRITON_ATTN (LLM(attention_backend=...); the env var is ignored by vLLM 0.34)')
    ap.add_argument('--top-k', type=int, default=-1); ap.add_argument('--top-p', type=float, default=TOP_P)
    ap.add_argument('--rep-pen', type=float, default=1.0); ap.add_argument('--min-p', type=float, default=0.0)
    ap.add_argument('--no-trtllm', action='store_true', help='attention_config use_trtllm_attention=False')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.input, encoding='utf-8')]
    if a.limit:
        rows = rows[:a.limit]
    rows = [r for i, r in enumerate(rows) if i % a.n_shards == a.shard]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f'shard_{a.shard}.pkl'
    st = pickle.load(open(path, 'rb')) if path.exists() else {'a_orig': {}, 'gen': {}, 'meta': {}}

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, dtype='bfloat16', enable_prefix_caching=not a.no_prefix_cache, max_model_len=CTX,
              gpu_memory_utilization=a.gpu_mem, seed=SEED0, enforce_eager=a.eager,
              **({'attention_backend': a.attn_backend} if a.attn_backend else {}),
              **({'attention_config': {'use_trtllm_attention': False}} if a.no_trtllm else {}))
    tok = llm.get_tokenizer()
    import vllm
    st['meta'].update(vllm=vllm.__version__, model=a.model, K=K, temperature=TEMP, top_p=TOP_P, seed0=SEED0,
                      system=SYSTEM, n_rows=len(rows), shard=a.shard, n_shards=a.n_shards,
                      prefix_cache=not a.no_prefix_cache, eager=a.eager, attn_backend=a.attn_backend, no_trtllm=a.no_trtllm,
                      top_p_used=a.top_p, top_k=a.top_k, min_p=a.min_p, rep_pen=a.rep_pen)

    # A1: a_orig for answers without \boxed{} (greedy reader completion of the full answer)
    todo = [r for r in rows if r['uid'] not in st['a_orig']]
    reqs, keys = [], []
    for r in todo:
        if r['a_orig'] is not None:
            st['a_orig'][r['uid']] = dict(a_orig=r['a_orig'], source='boxed')
            continue
        ids = prompt_ids(tok, r['problem']) + tok("\n\n".join(r['steps']) + AORIG_SUFFIX, add_special_tokens=False).input_ids
        reqs.append(TokensPrompt(prompt_token_ids=ids)); keys.append(r['uid'])
    if reqs:
        sp = SamplingParams(temperature=0.0, max_tokens=40)
        for u, o in zip(keys, llm.generate(reqs, sp)):
            txt = o.outputs[0].text
            st['a_orig'][u] = dict(a_orig=balanced(txt), source='reader', raw=txt)
    save_atomic(st, path)

    # continuations
    jobs = []
    for r in rows:
        p_ids = prompt_ids(tok, r['problem'])
        for t in r['t_list']:
            if (r['uid'], t) in st['gen']:
                continue
            ids = p_ids + prefix_ids(tok, r['steps'], t)
            jobs.append((r['uid'], t, ids))
    print(f'[gen] shard {a.shard}: {len(rows)} answers, {len(jobs)} prefixes to do, {len(st["gen"])} done', flush=True)
    t0 = time.time(); ntok = 0
    for c in range(0, len(jobs), a.chunk):
        if STOP['flag']:
            save_atomic(st, path); print('[gen] SIGTERM: checkpointed', flush=True); sys.exit(85)
        batch = jobs[c:c + a.chunk]
        reqs, sps = [], []
        for u, t, ids in batch:
            mx = min(MAX_NEW, CTX - len(ids))
            if mx <= 0:
                st['gen'][(u, t)] = dict(failure='context_overflow', prompt_len=len(ids)); continue
            reqs.append((u, t, ids)); sps.append(SamplingParams(n=K, temperature=TEMP, top_p=a.top_p, top_k=a.top_k, min_p=a.min_p,
                                                                 repetition_penalty=a.rep_pen, seed=seed_of(u, t),
                                                                 max_tokens=mx, logprobs=5))
        outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, _, ids in reqs], sps, use_tqdm=False)
        for (u, t, ids), o in zip(reqs, outs):
            conts = []
            for s in o.outputs:
                lp_s, top5 = [], []
                for tid, d in zip(s.token_ids, s.logprobs):
                    lp_s.append(float(d[tid].logprob))
                    top5.append([(int(k), float(v.logprob)) for k, v in d.items() if v.rank is not None and v.rank <= 5][:5])
                conts.append(dict(text=s.text, token_ids=list(s.token_ids), logprob=lp_s, top5=top5,
                                  finish_reason=s.finish_reason, a_hat=extract_boxed(s.text)))
                ntok += len(s.token_ids)
            st['gen'][(u, t)] = dict(prompt_len=len(ids), max_new=min(MAX_NEW, CTX - len(ids)), seed=seed_of(u, t), conts=conts)
        save_atomic(st, path)
        el = time.time() - t0
        print(f'[gen] {c + len(batch)}/{len(jobs)} prefixes, {ntok} tok, {ntok / max(el, 1):.0f} tok/s', flush=True)
    st['meta']['done'] = True; st['meta']['seconds'] = time.time() - t0
    save_atomic(st, path)
    print('[gen] DONE', flush=True)


if __name__ == '__main__':
    main()
