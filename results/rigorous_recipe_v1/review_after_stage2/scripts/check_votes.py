import sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '..')
import run as R1mod, rr_common as C
for prm in ['qwen_prm_7b', 'qwen_prm_72b']:
    cell = C.Cell(prm); out = {}
    for rung in ('R0', 'R1', 'R2', 'R3'):
        X, ab = R1mod.build(cell, rung)
        s, g, d = C.lsml(X, X[:, 0]); V = C.votes(cell, X, s, ab)
        VG, groups, ag = C.group_votes(V, g)
        out[rung] = (X, s, g, V, VG, ag)
    # channel-vote agreement (columns 2..17 for R0-R2) ignoring sign orientation
    for a, b in (('R0', 'R1'), ('R1', 'R2')):
        Va, Vb = out[a][3][:, 2:], out[b][3][:, 2:]
        agree = [max((Va[:, j] == Vb[:, j]).mean(), (Va[:, j] == -Vb[:, j]).mean()) for j in range(16)]
        diffraw = [(Va[:, j] != Vb[:, j]).mean() for j in range(16)]
        print(prm, a, 'vs', b, 'channel vote agreement min/median', round(min(agree), 4), round(float(np.median(agree)), 4),
              'raw disagreement median', round(float(np.median(diffraw)), 4))
        print('   PRM col0 vote agreement', (out[a][3][:, 0] == out[b][3][:, 0]).mean())
    X, s, g, V, VG, ag = out['R1']
    print(prm, 'R1 groups', g.tolist(), 'anchor group members', np.flatnonzero(g == g[0]).tolist())
    print('   GAP flag rate per non-absolute column', np.round((V[:, [0] + list(range(2, 18))] > 0).mean(0), 3).tolist())
    print('   anchor-group vote rate', (VG[:, ag] > 0).mean(), ' zp GAP rate', (V[:, 0] > 0).mean(), ' p>.5 rate', (V[:, 1] > 0).mean(),
          'true prev', cell.err[cell.keep].mean())
    # tie rate inside anchor group and what fraction of tie steps are errors
    tie = V[:, g == g[0]].mean(1) == 0
    print('   anchor tie rate', tie.mean(), 'err rate among ties', cell.err[tie].mean())
