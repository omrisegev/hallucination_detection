"""Dev-only, descriptive: simpler selection rules on the frozen corrected global score, at SynCal's count."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/Users/osegev/Desktop/hallucination_detection')
FZ = ROOT / 'results/syncal_cgcp_frozen_v1_2026-12-03'
S534 = ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01'
sys.path.insert(0, str(FZ))
import recipe as F


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


S2 = load('s2', S534 / 'stage2.py')
L, RA, Pos = S2.L, S2.RA, S2.Pos
STEPS = ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps'


def count_threshold(values, k):
    o = np.sort(values)[::-1]
    return float((o[k - 1] + o[k]) / 2)


out = {}
for bench in F.BENCHES:
    split = json.loads(S2.G.FULL_SPLIT.read_text())[bench]
    with np.load(STEPS / f'STEPS_{bench}_C.npz') as s:
        uids = s['uids'].astype(str)
        dev = np.array([split[u][1] == 'dev' for u in uids])
        p = F.pool(bench, s['offsets'], s['nonempty'], s['stats'], s['step5'], s['digit_active'], dev)
    data = S2.labels(bench, 'dev')
    off = p['off']
    assert np.array_equal(off, data.off)
    o = F.apply(p, F.load_params(FZ / f'PARAMS_{bench}.npz'))
    sc, k = o['score_corrected'], o['k']
    n = len(off) - 1
    arms = {'SynCal': o['syncal_frozen'], 'candidate (GAP+count+cp)': o['corrected_global_change_point'],
            'corrected GAP+count (no cp)': o['corrected_global']}
    amax = np.array([sc[a:b].max() for a, b in zip(off[:-1], off[1:])])
    if bench == 'processbench':
        t = count_threshold(amax, k)                       # same number of opened answers as SynCal
        first, peak, cp = (np.zeros(off[-1], bool) for _ in range(3))
        for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
            if amax[i] <= t:
                continue
            first[a + int(np.flatnonzero(sc[a:b] > t)[0])] = True
            peak[a + int(np.argmax(sc[a:b]))] = True
            cp[a + F.change_point(sc[a:b])] = True
        arms.update({'S1 first crossing': first, 'S2 peak': peak, 'S3 change point (onset)': cp})
    else:
        t = count_threshold(sc, k)                          # same number of flagged steps as SynCal
        arms['S1 threshold only (no GAP)'] = sc > t
    boot = Pos.Boot(data.group, draws=2000, seed=20261118)
    metric = 'F1' if bench == 'processbench' else 'PRMScore'
    scores, res = {}, {}
    for name, flags in arms.items():
        pred = L.pb_predict(flags, off)
        scores[name] = RA.score_flags(data, flags, boot.W, boot.gi, pred)
        res[name] = dict(value=round(float(scores[name]['_boot'][metric][0]), 2), units=F.units(bench, flags, off))
    for name in arms:
        if name != 'SynCal':
            d = scores[name]['_boot'][metric] - scores['SynCal']['_boot'][metric]
            res[name].update(vs_syncal=round(float(d[0]), 2), ci=[round(x, 2) for x in L.ci(d)],
                             share_le0=round(float(np.mean(d[1:] <= 0)), 4))
    out[bench] = res
    print('==', bench, 'dev', n, 'answers; k =', k)
    for name, r in res.items():
        print(f'  {name:32s}', r)
(Path(__file__).parent / 'simplify.json').write_text(json.dumps(out, indent=1))
