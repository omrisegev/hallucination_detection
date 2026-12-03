"""LABEL-FREE exploration 4: (i) sC-weight curve on the less-contaminated keepB pairs (artifact check);
(ii) SML (Parisi leading eigenvector of the off-diagonal correlation, sml_fuse_signed recipe) weights over the views
{z(s0), z(sg)} and {z(s0), z(sg), z(sC)} fitted on the REAL dev pool; Rule C's tau procedure on the fused score c;
candidates = f0 (GAP of head 1) or GAP on c."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L
R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    npair = ps['npair']; offp = ps['off']; f = ps['f']; cl_row = np.arange(offp[-1]) < offp[npair]
    mu_sg, sd_sg = real['sg'].mean(), real['sg'].std(); m_s0, sd_s0 = real['s0'].mean(), real['s0'].std()
    mu_sC, sd_sC = real['sC'].mean(), real['sC'].std()
    zr = dict(sg=(real['sg'] - mu_sg) / sd_sg, s0=(real['s0'] - m_s0) / sd_s0, sC=(L.expand(real['sC'], real['off']) - mu_sC) / sd_sC)
    zp = dict(sg=(ps['sg'] - mu_sg) / sd_sg, s0=(ps['s'] - m_s0) / sd_s0, sC=(L.expand(ps['sA'], offp) - mu_sC) / sd_sC)
    idxB = np.flatnonzero(ps['keepB']); rowsB = np.concatenate([np.arange(offp[i], offp[i + 1]) for i in idxB if i < npair])
    clB = np.zeros(offp[-1], bool); clB[rowsB] = True
    out = {'keepB_sC_curve': []}
    for th in np.round(np.linspace(-.3, .3, 13) * np.pi, 4):
        c = np.cos(th) * zp['sg'] + np.sin(th) * zp['sC']; ref = c[clB & f]
        cv = [P3.pmetric(bench, f & (c > P3.qtau(ref, b)), ps, idxB) for b in P3.GRID]
        b, m = P3.pick(cv); out['keepB_sC_curve'].append((round(th / np.pi, 3), b, round(m, 3)))
    print(bench, 'keepB sC curve (th/pi, beta, pmax):', out['keepB_sC_curve'])
    for views in (('s0', 'sg'), ('s0', 'sg', 'sC')):
        X = np.column_stack([zr[v] for v in views]); Rm = np.corrcoef(X.T); Ro = Rm - np.diag(np.diag(Rm))
        w, V = np.linalg.eigh(Ro); v = V[:, -1]; v = v if np.sum(v > 0) >= len(v) / 2 else -v
        c_r = np.column_stack([zr[x] for x in views]) @ v; c_p = np.column_stack([zp[x] for x in views]) @ v
        for cand in ('f0', 'gapc'):
            fr = real['f0'] if cand == 'f0' else L.gap_flags(c_r, real['off'])
            fp = f if cand == 'f0' else L.gap_flags(c_p, offp)
            ref = c_p[cl_row & fp]
            cv = [P3.pmetric(bench, fp & (c_p > P3.qtau(ref, b)), ps) for b in P3.GRID]
            b, m = P3.pick(cv); tau = P3.qtau(ref, b); flr = fr & (c_r > tau)
            pC = L.pb_predict(real['flagsC'], real['off']); pV = L.pb_predict(flr, real['off'])
            key = f"sml_{'_'.join(views)}_{cand}"
            out[key] = dict(weights=np.round(v, 4).tolist(), corr=np.round(Ro, 4).tolist(), beta=b, tau=round(float(tau), 4), pmax=round(m, 3),
                            real_zero=round(P3.zero_share(flr, real['off']), 4), real_keep_vs_f0=round(float(flr.sum() / real['f0'].sum()), 4),
                            gap_same_as_f0=round(float(np.mean(fr == real['f0'])), 4),
                            pred_same_as_C=round(float(np.mean(pV == pC)), 4),
                            open_agree_C=round(float(np.mean((pV >= 0) == (pC >= 0))), 4))
            print(' ', key, out[key])
    R[bench] = out
json.dump(R, open(f'{P3.OUT}/E4_EXPLORE.json', 'w'), indent=1)
