"""Compact per-prefix summary of the raw shards (runs next to the raw data; label-free).
  python summarize.py <out_dir with shard_*.pkl> <SUMMARY.json>
Per answer: a_orig, source. Per (uid, t): per continuation a_hat (raw boxed), finish_reason, n_tokens, mean sampled-token
logprob. Equality is graded later (stage2.py) with the repo grader."""
import glob, json, pickle, sys
src, dst = sys.argv[1], sys.argv[2]
a_orig, gen, meta = {}, {}, []
for p in sorted(glob.glob(f'{src}/shard_*.pkl')):
    st = pickle.load(open(p, 'rb'))
    a_orig.update(st['a_orig']); meta.append({k: v for k, v in st['meta'].items() if k != 'system'})
    for (u, t), g in st['gen'].items():
        if 'failure' in g:
            gen[f'{u}|{t}'] = dict(failure=g['failure']); continue
        gen[f'{u}|{t}'] = dict(prompt_len=g['prompt_len'], max_new=g['max_new'],
                               a_hat=[c['a_hat'] for c in g['conts']], finish=[c['finish_reason'] for c in g['conts']],
                               ntok=[len(c['token_ids']) for c in g['conts']],
                               mlp=[sum(c['logprob']) / max(len(c['logprob']), 1) for c in g['conts']])
json.dump(dict(meta=meta, a_orig={u: {k: v for k, v in d.items() if k != 'raw'} for u, d in a_orig.items()},
               gen=gen), open(dst, 'w'))
print('answers', len(a_orig), 'prefixes', len(gen), 'shards', len(meta), 'done', [m.get('done') for m in meta])
