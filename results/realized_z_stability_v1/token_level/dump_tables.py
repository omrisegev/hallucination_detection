"""Write the label-free tables used by the frozen arms to TABLES.json (for Drive / reruns without recomputation).
- token position-null tables (variant a): mean token chosen_surprisal and excess surprisal per token cell
  (cell = within-step bin * 16 + within-answer bin; bins in tl_lib.PS_EDGES / PA_EDGES), fit on dev or test tokens;
- realized_drv rise table is not needed by the frozen arms (b_skip16 has no table);
- T1 tables: pool median of answer-z per step position (cap 9) for cs / rz / rd, base features, dev and test pools.
No labels are read."""
from tl_common import *
D = load(); out = {'cell_def': dict(ps_edges=TL.PS_EDGES.tolist(), pa_edges=TL.PA_EDGES.tolist(), cell='ps_bin*16+pa_bin',
                                    min_cell=TL.MIN_CELL, sparse='global mean')}
for bench in ('processbench', 'prmbench'):
    t = D[bench, 't']; c = TL.cells(t); inst = t.step_of_tok >= 0
    for side in ('dev', 'test'):
        fit = D[bench, side]['tokmask'] & inst
        cnt = np.bincount(c[fit], minlength=int(c.max()) + 1)
        out[f'{bench}/{side}/token_null'] = dict(n_tokens=cnt.tolist(), cs=TL.fit_table(t.cs, c, fit).tolist(),
                                                 excess=TL.fit_table(t.ex, c, fit).tolist())
        P = D[bench, side]['P']; raw = SD.readout(P)
        out[f'{bench}/{side}/T1_pos_median'] = {f: {str(k): float(v) for k, v in TR.pos_table(raw[:, COL[f]], P).items()} for f in FEAT}
json.dump(out, open(HERE / 'TABLES.json', 'w'), indent=1)
print('ok', len(out))
