"""P2-lite shared pieces (recipe GRPO-maskfb-syncal-simple-frozen-v1, Omri approved 2026-12-06 20:31 UTC).
Pure python + numpy: used by the verl hook (venv) and the CPU checks.

Text handling is Stage A's (vppo_common): response text = tokenizer.decode(response ids, skip_special_tokens=True),
truncated after the first complete \boxed{...} line; steps = split_steps(text, prefilled_step1=True).
Token <-> step mapping is exact at the byte level: every response token is mapped to its UTF-8 bytes (byte-level BPE),
a token belongs to a step when its byte range overlaps the step's byte range in the response. Tokens after the box line,
separator whitespace and special tokens belong to no step.
"""
import re
import numpy as np
from vppo_common import BASE_TEMPLATE, split_steps, truncate_after_box, last_boxed, is_correct

MARK = 'Step 1:'
_PRE, _POST = BASE_TEMPLATE.split('{problem}')


def problem_from_prompt(prompt_text):
    assert prompt_text.startswith(_PRE) and prompt_text.endswith(_POST), prompt_text[:120]
    return prompt_text[len(_PRE):len(prompt_text) - len(_POST)]


def _bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_DECODER = {v: k for k, v in _bytes_to_unicode().items()}


class TokenBytes:
    """Per-token byte strings for a byte-level BPE tokenizer (Qwen); special tokens -> b''."""
    def __init__(self, tok):
        self.tok = tok
        self.special = set(tok.all_special_ids)
        self.cache = {}

    def __call__(self, tid):
        b = self.cache.get(tid)
        if b is None:
            if tid in self.special:
                b = b''
            else:
                s = self.tok.convert_ids_to_tokens(int(tid))
                if s is None:
                    b = b''
                else:
                    b = bytes(BYTE_DECODER[c] for c in s) if all(c in BYTE_DECODER for c in s) else s.encode('utf-8')
            self.cache[tid] = b
        return b


def response_layout(ids, tbytes, tok=None):
    """ids: response token ids (valid tokens only). Returns (text, token_byte_starts, token_byte_ends) where text is the
    decoded response (skip_special_tokens) and byte offsets index text.encode('utf-8')."""
    parts = [tbytes(int(t)) for t in ids]
    ends = np.cumsum([len(p) for p in parts]) if parts else np.zeros(0, int)
    starts = ends - np.array([len(p) for p in parts], int) if parts else np.zeros(0, int)
    raw = b''.join(parts)
    text = raw.decode('utf-8', errors='replace')
    if tok is not None:
        ref = tok.decode(list(map(int, ids)), skip_special_tokens=True)
        assert text == ref, 'byte layout differs from tokenizer.decode'
    return text, starts, ends


def step_char_spans(text, steps):
    """Char spans (in the RESPONSE text) of each step; step 1's marker 'Step 1:' is in the prompt, so its span starts at
    response char 0. Mirrors vppo_self_driver.separators (body = MARK + response)."""
    body, pos, spans = MARK + text, 0, []
    for s in steps:
        j = body.find(s, pos)
        assert j >= 0, 'step not found in its response'
        a, b = j - len(MARK), j + len(s) - len(MARK)
        spans.append((max(a, 0), b))
        pos = j + len(s)
    return spans


def separators(text, steps):
    body, pos, bounds = MARK + text, 0, []
    for s in steps:
        j = body.find(s, pos); assert j >= 0
        bounds.append((j, j + len(s))); pos = j + len(s)
    return [body[bounds[i][1]:bounds[i + 1][0]] for i in range(len(steps) - 1)]


def token_steps(text, steps, starts, ends):
    """Step index of every response token (-1 = none). Overlap at the byte level."""
    owner = np.full(len(starts), -1, int)
    for i, (a, b) in enumerate(step_char_spans(text, steps)):
        ba, bb = len(text[:a].encode('utf-8')), len(text[:b].encode('utf-8'))
        m = (starts < bb) & (ends > ba)
        owner[m & (owner < 0)] = i
    return owner


def parse(ids, tbytes, tok=None):
    """-> dict(text_full, text, steps or None, owner [T] step index per token, pred)."""
    full, starts, ends = response_layout(ids, tbytes, tok)
    text = truncate_after_box(full)
    steps = split_steps(text, prefilled_step1=True)
    owner = np.full(len(starts), -1, int) if steps is None else token_steps(text, steps, starts, ends)
    if steps is not None:   # tokens beyond the truncation belong to no step
        cut = len(text.encode('utf-8'))
        owner[starts >= cut] = -1
    return dict(text_full=full, text=text, steps=steps, owner=owner, pred=last_boxed(text))


def flagged_mask(owner, flagged_steps):
    return np.isin(owner, np.asarray(sorted(flagged_steps), int)) if flagged_steps else np.zeros(len(owner), bool)


def rel_bin(i, n, nbins=10):
    return min(int((i + .5) / n * nbins), nbins - 1)


def position_weights(flag_lists, nsteps, nbins=10):
    """Label-free histogram of the relative position of the detector's flagged steps in this batch (+1 smoothing)."""
    h = np.ones(nbins)
    for fl, n in zip(flag_lists, nsteps):
        for i in fl:
            h[rel_bin(i, n, nbins)] += 1
    return h / h.sum()


def random_matched_steps(owner, n_steps, target_tokens, weights, rng, nbins=10):
    """Random control: steps drawn without replacement with probability proportional to the batch's flag-position
    histogram, until the penalized token count is closest to target_tokens (the detector's own count on this answer).
    Returns (steps, tokens)."""
    tok_per = np.bincount(owner[owner >= 0], minlength=n_steps)[:n_steps]
    cand = [i for i in range(n_steps) if tok_per[i] > 0]
    if not cand or target_tokens <= 0:
        return [], 0
    w = np.array([weights[rel_bin(i, n_steps, nbins)] for i in cand], float)
    order = list(rng.choice(len(cand), size=len(cand), replace=False, p=w / w.sum()))
    chosen, total = [], 0
    for o in order:
        i = cand[o]
        if total + tok_per[i] >= target_tokens:
            if chosen and (target_tokens - total) < (total + tok_per[i] - target_tokens):
                break
            chosen.append(i); total += int(tok_per[i])
            break
        chosen.append(i); total += int(tok_per[i])
    return sorted(chosen), total
