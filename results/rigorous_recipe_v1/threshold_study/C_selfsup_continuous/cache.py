"""Cache per-cell C10 state to cache/<bench>_<prm>.pkl (local scratch artefact, labels included for evaluation)."""
import pickle, sys, time
from pathlib import Path
t0 = time.time()
import cc
print('import', time.time() - t0, flush=True)
out = Path(__file__).resolve().parent / 'cache'; out.mkdir(exist_ok=True)
cells = cc.CELLS if len(sys.argv) == 1 else [tuple(sys.argv[1:3])]
for b, p, *_ in cells:
    t = time.time(); d = cc.load_cell(b, p)
    try:
        pickle.dump(d, open(out / f'{b}_{p}.pkl', 'wb')); ok = 'pickled'
    except Exception as e:
        ok = f'pickle failed {e!r}'
    print(b, p, f'{time.time()-t:.0f}s', ok, 'n', len(d['pos']), 'answers', len(d['off']) - 1, 'prev10', round(d['f10']['prev'], 3), flush=True)
