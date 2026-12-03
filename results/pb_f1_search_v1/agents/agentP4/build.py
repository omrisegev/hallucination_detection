"""LABEL-FREE (agentP4). Builds pseudo-pair caches for several prefix designs with the frozen agentS2 pipeline
(pseudo.prefix_pool / pseudo.pipeline are imported, not reimplemented). No gold label is read: the label attributes of
the dev pool are deleted right after load_dev, so any accidental access raises.

Per benchmark and prefix design e(k) in {k, k+1, k+2, k+3 (capped at n-1), n-1 (full answer)}:
  pseudo-clean = parent steps 0..e, pseudo-wrong = child steps 0..e (child corrupted at k; pseudo first error = k).
Saved: per-step f (GAP flags inside the pseudo answer), sg (head 2), s (head-1 score); per-answer sA; pair metadata.
Also saved: real dev s0, f0, sgC, sC, n, sub, group (label-free)."""
import sys, json, time, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1'); sys.path.insert(0, f'{WS}/agentS2')
from common import load_dev, RA, L, S, D, WDIR
import pseudo as PS
LABELS = ('lab', 'err', 'y_ans', 'wrong_step', 'clean_step', 'keep', 'cls')
CACHE = f'{WS}/agentP4/cache'
DESIGNS = {'k': lambda k, n: k, 'k1': lambda k, n: min(k + 1, n - 1), 'k2': lambda k, n: min(k + 2, n - 1),
           'k3': lambda k, n: min(k + 3, n - 1), 'full': lambda k, n: n - 1}


def strip_labels(Cd):
    for a in LABELS:
        if hasattr(Cd, a): delattr(Cd, a)


def main():
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    for bench in ('processbench', 'prmbench'):
        t0 = time.time()
        B = load_dev(bench, draws=10); Cd = B['Cd']; strip_labels(Cd)
        s0, f0, sC, sgC = B['s0'], B['f0'], B['sC'], B['sgC']; nC = np.diff(Cd.off)
        sub_real = Cd.sub if bench == 'processbench' else np.array(['all'] * Cd.n)
        first_flag = L.pb_predict(f0, Cd.off)
        meta = dict(fam=[], k=[], n=[], pj=[], child=[])
        pools = {}
        for V in ('V3', 'V4'):
            P = D.load_pool(WDIR, bench, V, split); P = P.subset(P.side == 'dev'); P, drop = RA.aligned(P, Cd)
            assert drop == 0
            pools[V] = P; pj = RA.parent_index(P, Cd)
            for j in range(P.n):
                k = int(P.k[j])
                if k < 1: continue
                meta['fam'].append(V); meta['k'].append(k); meta['n'].append(int(nC[pj[j]])); meta['pj'].append(int(pj[j])); meta['child'].append(j)
        M = {a: np.array(b) for a, b in meta.items()}
        out = dict(fam=M['fam'], k=M['k'], n=M['n'], pj=M['pj'], child=M['child'],
                   parent_uid=Cd.uids[M['pj']], group=Cd.group[M['pj']], sub=PS.subset_of(Cd.uids[M['pj']]),
                   parent_first_flag=first_flag[M['pj']], parent_sC=sC[M['pj']],
                   real_s0=s0, real_f0=f0, real_sC=sC, real_sg=sgC, real_off=Cd.off, real_n=nC, real_sub=sub_real,
                   real_group=Cd.group, real_uids=Cd.uids, real_pos=Cd.pos)
        for dn, fe in DESIGNS.items():
            e = np.array([fe(k, n) for k, n in zip(M['k'], M['n'])])
            items_c = [(Cd, p, int(ee)) for p, ee in zip(M['pj'], e)]
            items_w = [(pools[V], j, int(ee)) for V, j, ee in zip(M['fam'], M['child'], e)]
            Pc = PS.prefix_pool(items_c, bench); Pw = PS.prefix_pool(items_w, bench)
            rc, rw = PS.pipeline(Pc, B), PS.pipeline(Pw, B)
            assert (np.diff(Pc.off) == e + 1).all() and (np.diff(Pw.off) == e + 1).all()
            for side, r, Pp in (('c', rc, Pc), ('w', rw, Pw)):
                out[f'{dn}_{side}_f'] = r['f']; out[f'{dn}_{side}_sg'] = r['sg']; out[f'{dn}_{side}_s'] = r['s']
                out[f'{dn}_{side}_sA'] = r['sA']; out[f'{dn}_{side}_pos'] = Pp.pos
            out[f'{dn}_e'] = e
            print(bench, dn, 'pairs', len(e), 'mean len', round(float(np.mean(e + 1)), 2), f'{time.time() - t0:.1f}s', flush=True)
        # sanity (label-free): the full-answer parent pipeline vs the real dev pool
        same = np.array([np.array_equal(out['full_c_f'][a:b], f0[Cd.off[p]:Cd.off[p + 1]]) for p, a, b in
                         zip(M['pj'], np.r_[0, np.cumsum(M['n'])][:-1], np.cumsum(M['n']))])
        print(bench, 'full parent GAP flags equal real f0 in', round(float(same.mean()), 4), 'of pairs', flush=True)
        np.savez_compressed(f'{CACHE}/PAIRS_{bench}.npz', **out)
        print(bench, 'saved', f'{time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
