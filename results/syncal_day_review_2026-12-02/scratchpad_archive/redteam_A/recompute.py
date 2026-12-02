import numpy as np, json, hashlib
R = '/Users/osegev/Desktop/hallucination_detection/results/'; E = R + 'ssl_corrected_global_score_v1_2026-12-01/'
F = {'FREEZE': E + 'FREEZE.json', 'PROTOCOL': E + 'PROTOCOL.md', 'pb_gold': R + 'prm_boost_processbench_v1/local/processbench_gold.json',
     'prmb_labels': R + 'ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/prmbench_C_labels.json',
     'SPLIT': R + 'ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/SPLIT.json',
     'processbench': E + 'FROZEN_processbench_test.npz', 'prmbench': E + 'FROZEN_prmbench_test.npz'}
H = {k: hashlib.sha256(open(p, 'rb').read()).hexdigest() for k, p in F.items()}
FZ = json.load(open(F['FREEZE'])); SPLIT = json.load(open(F['SPLIT'])); A = ['syncal_frozen', 'corrected_global', 'corrected_global_mean']
for k, v in H.items(): print('sha256', k, v)
for b in ('processbench', 'prmbench'): print('hash match', b, H[b] == FZ['benchmarks'][b]['sides']['test']['sha256'])
print('protocol/split hash match', H['PROTOCOL'] == FZ['protocol_sha256'], H['SPLIT'] == FZ['inputs_sha256'][F['SPLIT'][len(R) - 8:]])
def W(G, B, seed):  # claimed scheme: one rng, B sequential draws of G group indices
    rng = np.random.default_rng(seed); return np.array([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)], float)
def setup(b):
    z = np.load(F[b]); u = z['uids']; off = z['off']; ns = np.diff(off); sp = SPLIT[b]
    assert len(set(u)) == len(u) and all(sp[x][1] == 'test' for x in u) and set(u) == {x for x, v in sp.items() if v[1] == 'test'}
    g = np.unique([sp[x][0] for x in u], return_inverse=True)[1]; print(b, 'answers', len(u), 'groups', g.max() + 1, 'steps', off[-1])
    th = FZ['benchmarks'][b]['sides']['test']['thresholds']; gap = z['gap']
    sf = gap & (z['score_original'] > th['syncal_frozen']); print(' syncal_frozen == gap&(orig>tau):', (sf == z['syncal_frozen']).all())
    if b == 'processbench':
        k = int(sum(sf[off[i]:off[i + 1]].any() for i in range(len(u)))); seg = lambda s: [s[off[i]:off[i + 1]][gap[off[i]:off[i + 1]]].max() for i in range(len(u)) if gap[off[i]:off[i + 1]].any()]
    else:
        k = int(sf.sum()); seg = lambda s: s[gap]
    for arm, sc in (('corrected_global', 'score_corrected'), ('corrected_global_mean', 'score_mean')):
        v = np.sort(np.asarray(seg(z[sc])))[::-1]; t = (v[k - 1] + v[k]) / 2; fl = gap & (z[sc] > t)
        print(f' {arm}: k={k} FREEZE k={FZ["benchmarks"][b]["sides"]["test"]["k"]} n_vals={len(v)} t={t!r} FREEZE t={th[arm]!r} tie={v[k-1]==v[k]} '
              f'gap(k)={v[k-1]-v[k]:.3g} flags exact={(fl == z[arm]).all()} diff_steps={(fl != z[arm]).sum()}')
    return z, u, off, ns, g, g.max() + 1
def pb_metric(C):  # C: (..., 4 subsets, [n_err, n_clean, hit_err, hit_clean]) -> official F1
    ea = 100 * C[..., 2] / C[..., 0]; ca = 100 * C[..., 3] / C[..., 1]; return np.mean(2 * ea * ca / (ea + ca), -1)
def prmb_metric(C):  # C: (..., [tp, fp, fn, tn]) positive class = valid step, predicted valid = not flagged
    tp, fp, fn, tn = (C[..., i] for i in range(4)); return 50 * (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn))
z, u, off, ns, g, G = setup('processbench'); gold = {r['uid']: r for r in json.load(open(F['pb_gold']))}
lab = np.array([gold[x]['label'] for x in u]); subs = sorted({gold[x]['subset'] for x in u}); s = np.array([subs.index(gold[x]['subset']) for x in u])
print(' n_steps match', all(gold[x]['n_steps'] == ns[i] for i, x in enumerate(u)), 'label<n_steps', (lab < ns).all(), 'subsets', subs,
      'err/clean per subset', [(int(((s == j) & (lab >= 0)).sum()), int(((s == j) & (lab < 0)).sum())) for j in range(4)])
PB = {}
for a in A:
    pr = np.array([(np.flatnonzero(z[a][off[i]:off[i + 1]])[:1].tolist() or [-1])[0] for i in range(len(u))]); hit = pr == lab
    cols = np.stack([lab >= 0, lab < 0, hit & (lab >= 0), hit & (lab < 0)], 1).astype(float)
    M = np.zeros((G, 4, 4)); np.add.at(M, (g, s), cols); PB[a] = M
    print(f' PB {a}: F1={pb_metric(M.sum(0)):.4f} answers_flagged={int((pr >= 0).sum())} exact_err={int(cols[:, 2].sum())} clean_ok={int(cols[:, 3].sum())} perF1={[round(float(pb_metric(M.sum(0)[j:j + 1])), 2) for j in range(4)]}')
z2, u2, off2, ns2, g2, G2 = setup('prmbench'); L = {r['idx']: r for r in json.load(open(F['prmb_labels']))}
err = np.zeros(off2[-1], bool); keep = np.zeros(off2[-1], bool); oor = 0
for i, x in enumerate(u2):
    r = L[x]; assert r['n_steps'] == ns2[i]; keep[off2[i]:off2[i + 1]] = r['classification'] != 'correct'
    for e in r['error_steps']:
        if 1 <= e <= ns2[i]: err[off2[i] + e - 1] = True
        else: oor += 1
cls = np.array([L[x]['classification'] for x in u2]); sg = np.repeat(g2, ns2)
print(' n_steps match True; non-correct answers', int((cls != 'correct').sum()), 'pool steps', int(keep.sum()), 'error steps in pool', int((err & keep).sum()),
      'error steps in correct answers', int((err & ~keep).sum()), 'out-of-range annotations', oor, 'pool groups', len(np.unique(sg[keep])))
PR = {}
for a in A:
    f = z2[a]; cols = [keep & ~err & ~f, keep & err & ~f, keep & ~err & f, keep & err & f]
    PR[a] = np.stack([np.bincount(sg, c.astype(float), G2) for c in cols], 1); print(f' PRMB {a}: PRMScore={prmb_metric(PR[a].sum(0)):.4f} flagged_steps={int(f.sum())} counts={PR[a].sum(0).astype(int).tolist()}')
for name, B, seed in (('claimed', 2000, 20261118), ('independent', 10000, 7)):
    for bench, D, GG, met in (('PB', PB, G, pb_metric), ('PRMB', PR, G2, prmb_metric)):
        w = W(GG, B, seed); m = {a: met(np.tensordot(w, D[a], 1)) for a in A}
        for x, y in (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean')):
            d = m[x] - m[y]; pt = met(D[x].sum(0)) - met(D[y].sum(0)); lo, hi = np.percentile(d, [2.5, 97.5])
            print(f'{name:11s} {bench:4s} {x}-{y}: point={pt:+.4f} CI=[{lo:+.4f}, {hi:+.4f}] P(d<=0)={np.mean(d <= 0):.4f} B={B} seed={seed}')
