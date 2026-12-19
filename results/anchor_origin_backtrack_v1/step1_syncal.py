"""Step 1 rerun with the frozen SynCal-corrected-simple-v1 next to TELE16 and PRM-7B/72B (PB dev wrong answers).
Usage: python step1_syncal.py <hd_collection_data dir> <SYNCAL_G_processbench_dev.npz>
SynCal readouts: argmax G (threshold-free) and the frozen PB rule (first step with G > TAU; no flag = miss)."""
import sys, json
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
SG = np.load(sys.argv[2])
sys.argv = [sys.argv[0], sys.argv[1]]
exec(open(OUT / 'anchor_origin.py').read().split("if __name__")[0])

D = load()
pos = {u: i for i, u in enumerate(D['uids'])}
su, soff, G, pred = SG['uids'].astype(str), SG['off'], SG['G'], SG['prediction']
assert (SG['original_index'] == np.concatenate([np.arange(b - a) for a, b in zip(soff[:-1], soff[1:])])).all()
dev_wrong = []
for j, u in enumerate(su):
    i = pos[u]; assert D['side'][i] == 'dev' and soff[j + 1] - soff[j] == len(D['corr'][i])
    if (~D['corr'][i]).any(): dev_wrong.append((i, j))
idx = np.array([i for i, _ in dev_wrong]); K = np.array([int(np.argmax(~D['corr'][i])) for i in idx])
N = np.array([len(D['corr'][i]) for i in idx])
print('dev wrong', len(idx))
P = {}
P[('SynCal', 'argmax')] = np.array([int(np.argmax(G[soff[j]:soff[j + 1]])) for _, j in dev_wrong])
P[('SynCal', 'tau_first')] = np.array([int(pred[j]) for _, j in dev_wrong])
for name in ('TELE', 'PRM-7B', 'PRM-72B'):
    R = readouts(D, name)
    for rd in ('argmax', 'gap'): P[(name, rd)] = np.array([R[i][rd] for i in idx])
rng0 = SEED
res = {}
for (name, rd), pr in P.items():
    noflag = pr < 0; lag = np.where(noflag, -999, pr - K)
    hits = {t: ((lag >= 0) & (lag <= t)).astype(float) for t in range(4)}
    ch = {t: float(np.mean([min(t + 1, n - kk) / n for kk, n in zip(K, N)])) for t in range(4)}
    rng = np.random.default_rng(rng0); ci = {}
    for t, h in hits.items():
        bs = [h[b].mean() for b in boot_idx(D['grp'], idx, rng)]
        ci[t] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    fl = ~noflag; late = lag[fl] >= 1
    res[f'{name}|{rd}'] = dict(hit={t: float(h.mean()) for t, h in hits.items()}, ci=ci, chance=ch,
        before=float((fl & (lag < 0)).mean()), at=float((lag == 0).mean()), after=float((fl & (lag > 0)).mean()),
        noflag=float(noflag.mean()), late_within3=float(((lag[fl] >= 1) & (lag[fl] <= 3)).sum() / max(1, late.sum())),
        lag_hist={int(v): int((np.clip(lag[fl], -6, 10) == v).sum()) for v in range(-6, 11)})
    r = res[f'{name}|{rd}']
    print(f"{name:8s} {rd:9s} hit k0-3 " + ' '.join(f"{r['hit'][t]:.3f}" for t in range(4)) +
          f" | before {r['before']:.2f} at {r['at']:.2f} after {r['after']:.2f} noflag {r['noflag']:.2f} | excess k0 {r['hit'][0]-ch[0]:+.3f} k3 {r['hit'][3]-ch[3]:+.3f}")
late = N - K - 1; ok = late > 0
res['uniform_late_within3'] = float(np.mean(np.minimum(3, late[ok]) / late[ok]))
(OUT / 'RESULTS_step1_syncal.json').write_text(json.dumps(res, indent=1))
np.savez_compressed(OUT / 'LAGS_step1_syncal.npz', K=K, N=N, **{f'{a}|{b}': v for (a, b), v in P.items()})
