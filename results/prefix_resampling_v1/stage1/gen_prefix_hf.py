"""HF-transformers backend of gen_prefix.py (same inputs/outputs/prompt), the stack the telemetry ran on
(AutoModelForCausalLM, bf16, sdpa, NGC container). Asked by Omri 2026-12-20 after the vLLM/FlashInfer smoke produced
uniform-distribution garbage.

Differences from the vLLM path (recorded in meta):
- Sampling: HF generate (do_sample, temperature 0.7, top_p 0.95), B prefixes x K=8 per batch, left padding.
  The RNG is seeded per batch with seed_of(first uid, t) of the batch; batches are formed deterministically
  (shard rows in input order, prefixes sorted by length). Per-prefix seeds as in the vLLM path are not possible.
- max_new per batch = min(2048, 4096 - longest prompt in the batch) (<= the per-prefix value).
- Logprobs: one teacher-forced forward pass over prompt + continuation (raw model distribution, as telemetry):
  sampled-token logprob and top-5 per generated token.
  python gen_prefix_hf.py --input ... --model <dir> --out <dir> [--shard i --n-shards n] [--limit N] [--batch 24]
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_prefix as GP
from gen_prefix import K, TEMP, TOP_P, SEED0, MAX_NEW, CTX, SYSTEM, AORIG_SUFFIX, STOP

import torch


def teacher_logprobs(mdl, seqs, plens, glens, dev):
    """seqs: list of full id lists (prompt+gen). Returns per seq (sampled lp list, top5 list) over the gen part."""
    out = []
    for i in range(0, len(seqs), 16):
        ch = seqs[i:i + 16]; L = max(len(s) for s in ch)
        x = torch.full((len(ch), L), 0, dtype=torch.long); m = torch.zeros((len(ch), L), dtype=torch.long)
        for j, s in enumerate(ch):
            x[j, :len(s)] = torch.tensor(s); m[j, :len(s)] = 1
        with torch.no_grad():
            logits = mdl(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
        for j, s in enumerate(ch):
            p, g = plens[i + j], glens[i + j]
            if g == 0:
                out.append(([], [])); continue
            lp = torch.log_softmax(logits[j, p - 1:p - 1 + g].float(), -1)
            tgt = torch.tensor(s[p:p + g], device=dev)
            samp = lp.gather(1, tgt[:, None])[:, 0].tolist()
            v, ix = lp.topk(5, -1)
            out.append((samp, [list(zip(a, b)) for a, b in zip(ix.tolist(), v.tolist())]))
        del logits
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--n-shards', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--batch', type=int, default=24)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.input, encoding='utf-8')]
    if a.limit:
        rows = rows[:a.limit]
    rows = [r for i, r in enumerate(rows) if i % a.n_shards == a.shard]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f'shard_{a.shard}.pkl'
    st = pickle.load(open(path, 'rb')) if path.exists() else {'a_orig': {}, 'gen': {}, 'meta': {}}

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    mdl = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": 0} if torch.cuda.is_available() else None,
                                               attn_implementation="sdpa").eval()
    dev = next(mdl.parameters()).device
    eos = [tok.convert_tokens_to_ids(x) for x in ('<|im_end|>', '<|endoftext|>')]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[-1]
    st['meta'].update(backend='hf', transformers=str(transformers.__version__), torch=str(torch.__version__), model=a.model, K=K,
                      temperature=TEMP, top_p=TOP_P, seed0=SEED0, system=SYSTEM, n_rows=len(rows), shard=a.shard,
                      n_shards=a.n_shards, batch=a.batch, attn='sdpa', seeding='per batch: seed_of(first uid,t)')

    def generate(prompts, sample, max_new, seed):
        L = max(len(p) for p in prompts)
        x = torch.full((len(prompts), L), pad, dtype=torch.long); m = torch.zeros((len(prompts), L), dtype=torch.long)
        for j, p in enumerate(prompts):          # left padding
            x[j, L - len(p):] = torch.tensor(p); m[j, L - len(p):] = 1
        torch.manual_seed(seed)
        kw = dict(do_sample=True, temperature=TEMP, top_p=TOP_P, top_k=0) if sample else dict(do_sample=False)
        with torch.no_grad():
            o = mdl.generate(input_ids=x.to(dev), attention_mask=m.to(dev), max_new_tokens=max_new, eos_token_id=eos,
                             pad_token_id=pad, **kw)
        res = []
        for j in range(len(prompts)):
            g = o[j, L:].tolist(); fin = 'length'
            for k, tid in enumerate(g):
                if tid in eos:
                    g = g[:k]; fin = 'stop'; break
            res.append((g, fin))
        return res

    # A1: reader-completed a_orig (greedy, 40 tokens)
    todo = [r for r in rows if r['uid'] not in st['a_orig']]
    need = []
    for r in todo:
        if r['a_orig'] is not None:
            st['a_orig'][r['uid']] = dict(a_orig=r['a_orig'], source='boxed')
        else:
            need.append((r['uid'], GP.prompt_ids(tok, r['problem']) +
                         tok("\n\n".join(r['steps']) + AORIG_SUFFIX, add_special_tokens=False).input_ids))
    for i in range(0, len(need), 16):
        ch = need[i:i + 16]
        for (u, _), (g, _) in zip(ch, generate([p for _, p in ch], False, 40, SEED0)):
            txt = tok.decode(g, skip_special_tokens=True)
            st['a_orig'][u] = dict(a_orig=GP.balanced(txt), source='reader', raw=txt)
    GP.save_atomic(st, path)

    jobs = []
    for r in rows:
        p_ids = GP.prompt_ids(tok, r['problem'])
        for t in r['t_list']:
            if (r['uid'], t) not in st['gen']:
                jobs.append((r['uid'], t, p_ids + GP.prefix_ids(tok, r['steps'], t)))
    jobs.sort(key=lambda j: len(j[2]))
    print(f'[gen-hf] shard {a.shard}: {len(rows)} answers, {len(jobs)} prefixes to do, {len(st["gen"])} done', flush=True)
    t0 = time.time(); ntok = 0
    for c in range(0, len(jobs), a.batch):
        if STOP['flag']:
            GP.save_atomic(st, path); print('[gen-hf] SIGTERM: checkpointed', flush=True); sys.exit(85)
        batch = jobs[c:c + a.batch]
        mx = min(MAX_NEW, CTX - max(len(ids) for _, _, ids in batch))
        if mx <= 0:
            raise SystemExit('context overflow in batch')
        seed = GP.seed_of(batch[0][0], batch[0][1])
        prompts = [ids for _, _, ids in batch for _ in range(K)]
        gens = generate(prompts, True, mx, seed)
        lps = teacher_logprobs(mdl, [p + g for p, (g, _) in zip(prompts, gens)], [len(p) for p in prompts],
                               [len(g) for g, _ in gens], dev)
        for bi, (u, t, ids) in enumerate(batch):
            conts = []
            for k in range(K):
                g, fin = gens[bi * K + k]; samp, top5 = lps[bi * K + k]
                txt = tok.decode(g, skip_special_tokens=True)
                conts.append(dict(text=txt, token_ids=g, logprob=samp, top5=top5, finish_reason=fin,
                                  a_hat=GP.extract_boxed(txt)))
                ntok += len(g)
            st['gen'][(u, t)] = dict(prompt_len=len(ids), max_new=mx, seed=seed, batch_first=(batch[0][0], batch[0][1]),
                                     conts=conts)
        GP.save_atomic(st, path)
        el = time.time() - t0
        print(f'[gen-hf] {c + len(batch)}/{len(jobs)} prefixes, {ntok} tok, {ntok / max(el, 1):.0f} tok/s', flush=True)
    st['meta']['done'] = True; st['meta']['seconds'] = time.time() - t0
    GP.save_atomic(st, path)
    print('[gen-hf] DONE', flush=True)


if __name__ == '__main__':
    main()
