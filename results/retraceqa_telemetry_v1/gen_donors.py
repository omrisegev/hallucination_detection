"""S1 of the ReTraceQA telemetry run: V4 donor traces (plan section 2, D5; approved by Omri 2026-12-19).

ReTraceQA has one trace per question, so V4 (replace step k by a step of another answer to the same question) has no
donor. For every question, its own generator samples N_SAMPLES new traces in the ReTraceQA generation context
(system + user prompt of answers.json, chat template, temperature .7, top_p .95, max 2048 new tokens), then the paper's
benchmark filter applies (src/benchmark/create_benchmark.py @ 4183556b: split on '\\n\\n' or '\\n', merge a last step
< 10 chars into the previous one, drop traces with 'nswer:\\n', keep 4-10 steps). The paper used vLLM; this uses HF
generate (offline compute nodes, wheelhouse transformers 4.57.6). Donors are inputs only. No label is read.

  python gen_donors.py --answers answers.json --generator Qwen2.5-1.5B-Instruct --model <hub id or snapshot> --out DIR
Output: DIR/donors_<generator>.json (resumable checkpoint, atomic writes) + DIR/donors_<generator>.manifest.json
"""
import argparse, hashlib, json, os, re, signal, sys, time

import torch

N_SAMPLES, TEMP, TOP_P, MAX_NEW = 6, 0.7, 0.95, 2048
MIN_STEPS, MAX_STEPS = 4, 10
DATE_STRING = '26 Jul 2024'   # pinned Llama-3.x template date (Omri 2026-12-20), same as the telemetry driver
STOP = {'flag': False}
signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))


def paper_steps(text):
    """create_benchmark.parse_model_output + filters. Returns the step list or None."""
    if re.search(r'nswer:\n', text): return None
    steps = [s.strip() for s in re.split(r'\n\n|\n', text)]
    if len(steps[-1]) < 10 and len(steps) > 1:
        steps[-2] = f'{steps[-2]} {steps[-1]}'; steps.pop(-1)
    return steps if MIN_STEPS <= len(steps) <= MAX_STEPS else None


def save_atomic(path, obj):
    tmp = path + '.tmp'; json.dump(obj, open(tmp, 'w')); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', required=True); ap.add_argument('--generator', required=True)
    ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=16, help='prompts per generate call (x N_SAMPLES sequences)')
    ap.add_argument('--limit', type=int, default=None, help='smoke only')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [r for r in json.load(open(a.answers)) if r['generator'] == a.generator][:a.limit]
    if not rows: sys.exit(f'no rows for generator {a.generator}')
    out = os.path.join(a.out, f'donors_{a.generator}.json')
    done = json.load(open(out)) if os.path.exists(out) else {}
    tok = AutoTokenizer.from_pretrained(a.model, padding_side='left')
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={'': 0},
                                               attn_implementation='sdpa').eval()
    todo = [r for r in rows if r['uid'] not in done]; t0 = time.time()
    print(f'[donors] {a.generator}: {len(rows)} questions, {len(todo)} to do', flush=True)
    for b in range(0, len(todo), a.batch):
        if STOP['flag']: break
        chunk = todo[b:b + a.batch]
        prompts = [tok.apply_chat_template([{'role': 'system', 'content': r['system']},
                                            {'role': 'user', 'content': r['question']}],
                                           tokenize=False, add_generation_prompt=True,
                                           date_string=DATE_STRING) for r in chunk]   # = driver CHAT_SYSTEM_DATE
        enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(mdl.device)
        seed = int(hashlib.sha256((a.generator + chunk[0]['uid']).encode()).hexdigest()[:8], 16)
        torch.manual_seed(seed)
        with torch.no_grad():
            g = mdl.generate(**enc, do_sample=True, temperature=TEMP, top_p=TOP_P, max_new_tokens=MAX_NEW,
                             num_return_sequences=N_SAMPLES, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        for i, r in enumerate(chunk):
            samples = []
            for j in range(N_SAMPLES):
                t = texts[i * N_SAMPLES + j]; st = paper_steps(t)
                samples.append(dict(gen_index=j, text=t, steps=st, passed=st is not None))
            done[r['uid']] = dict(group=r['group'], generator=a.generator, seed=seed, samples=samples)
        save_atomic(out, done)
        print(f'[donors] {len(done)}/{len(rows)} ({time.time() - t0:.0f}s)', flush=True)
    n_pass = sum(s['passed'] for d in done.values() for s in d['samples'])
    man = dict(generator=a.generator, model=a.model, model_revision=getattr(mdl.config, '_commit_hash', None),
               n_questions=len(rows), n_done=len(done), complete=len(done) == len(rows), n_samples=N_SAMPLES,
               temperature=TEMP, top_p=TOP_P, max_new_tokens=MAX_NEW, n_passed=n_pass,
               questions_with_donor=sum(any(s['passed'] for s in d['samples']) for d in done.values()),
               seconds=round(time.time() - t0, 1))
    save_atomic(os.path.join(a.out, f'donors_{a.generator}.manifest.json'), man); print(json.dumps(man), flush=True)
    sys.exit(0 if man['complete'] else 85)


if __name__ == '__main__':
    main()
