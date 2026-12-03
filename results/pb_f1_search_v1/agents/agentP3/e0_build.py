"""LABEL-FREE: build and cache real + pseudo arrays per benchmark (parity with agentS2 stored pseudo arrays asserted)."""
import sys, time, pickle, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
for bench in ('processbench', 'prmbench'):
    t0 = time.time(); B, real, ps = P3.build(bench)
    pickle.dump(dict(real=real, ps=ps), open(f'{P3.OUT}/CACHE_{bench}.pkl', 'wb'))
    print(bench, 'pairs', ps['npair'], 'pseudo steps', ps['off'][-1], 'real answers', len(real['n']), f'{time.time()-t0:.1f}s')
