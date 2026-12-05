"""HF transformers sampling backend (vLLM is not available on AIRCC; Omri chose HF generate 2026-12-05).
generate(model_id, prompts, n, ...) -> list (per prompt) of list of dict(text, finish).
Per-sequence stop: a complete final \\boxed{...} line, or the model starting a new 'Problem:'.
Left padding, bf16, batches of `batch` prompts x n samples. Seeded per batch for reproducibility."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vppo_common import truncate_after_box

_CACHE = {}


def load(model_id):
    if model_id not in _CACHE:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id, padding_side='left')
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map={'': 0},
                                                   attn_implementation='sdpa').eval()
        _CACHE[model_id] = (mdl, tok)
    return _CACHE[model_id]


def _done_text(t):
    return truncate_after_box(t) != t or '\nProblem:' in t


def generate(model_id, prompts, n, temperature=1.0, top_p=1.0, max_new=4096, seed=0, batch=16, check_every=32,
             log=True):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    mdl, tok = load(model_id)

    class BoxStop(StoppingCriteria):
        def __init__(self, plen):
            self.plen, self.step, self.done = plen, 0, None

        def __call__(self, input_ids, scores, **kw):
            self.step += 1
            if self.done is None:
                self.done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            if self.step % check_every == 0:
                for i in torch.nonzero(~self.done).flatten().tolist():
                    if _done_text(tok.decode(input_ids[i, self.plen:], skip_special_tokens=True)):
                        self.done[i] = True
            return self.done.clone()

    out, t0 = [], time.time()
    for b in range(0, len(prompts), batch):
        chunk = prompts[b:b + batch]
        enc = tok(chunk, return_tensors='pt', padding=True).to(mdl.device)
        plen = enc['input_ids'].shape[1]
        torch.manual_seed(seed + b)
        with torch.no_grad():
            g = mdl.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p, max_new_tokens=max_new,
                             num_return_sequences=n, pad_token_id=tok.pad_token_id,
                             stopping_criteria=StoppingCriteriaList([BoxStop(plen)]))
        for p in range(len(chunk)):
            res = []
            for k in range(n):
                ids = g[p * n + k, plen:]
                text = tok.decode(ids, skip_special_tokens=True)
                n_tok = int((ids != tok.pad_token_id).sum())
                finish = 'stop' if (_done_text(text) or n_tok < max_new) else 'length'
                if '\nProblem:' in text:
                    text = text.split('\nProblem:')[0]
                res.append(dict(text=text, finish=finish))
            out.append(res)
        if log:
            print(f'[hf_gen] {min(b + batch, len(prompts))}/{len(prompts)} prompts, {time.time() - t0:.0f}s', flush=True)
    return out
