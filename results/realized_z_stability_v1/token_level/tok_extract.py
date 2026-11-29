"""Compact per-token telemetry for the token-level fixes of chosen_surprisal / realized_z / realized_drv (CPU, no labels).

Input: the raw C-run telemetry pickle of one benchmark (standalone Qwen2.5-Math-7B-Instruct, teacher-forced;
Drive cluster_results/ssl_one_experiment_v1/aircc/runs/<bench>_C/*.pkl). Processing mirrors extract_steps.py
(mask_like_builders = mask1 + pre-empty handling, records sorted by idx, validate_telemetry token matrix).

Per token (masked trace): cs = risk-oriented chosen_surprisal token value (bank11 column 2), ex = excess surprisal
(-log q - H on the renormalized top-50), ve = varentropy of q, cens = provided token outside top-50, tid = token id,
pa = token index within the answer, ps = token index within its step (-1 outside every step).
Per step (STEPS row layout, PRMBench keeps empty steps): span (a, b) in answer-local token indices.
Parity gate: rz/rd recomputed with external_banks_v4 on the non-empty spans and cs Top10 == STEPS npz (<=1e-5).

    python tok_extract.py <raw.pkl> <STEPS_<bench>_C.npz> <out.npz>
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'results/bench_gap_diagnosis_v1/readout_alternatives'))
from extract_readouts import mask_like_builders, safe_row  # noqa: E402
from spectral_utils.external_generalization.fusion import validate_telemetry  # noqa: E402
from spectral_utils.external_generalization._bank11.chosen_token_calibration import token_calibration  # noqa: E402
from spectral_utils import external_banks_v4 as E  # noqa: E402

CS_COL = 2


def main(raw_p, steps_p, out_p):
    t0 = time.perf_counter()
    raw = pickle.load(open(raw_p, 'rb')); masked, n_failed, pre_empty = mask_like_builders(raw); del raw
    recs = sorted(masked.values(), key=lambda e: str(e['idx'])); del masked
    F = np.load(steps_p); uids = F['uids'].astype(str); off = F['offsets']; ne = F['nonempty'].astype(bool)
    assert [str(e['idx']) for e in recs] == list(uids), 'record order differs from STEPS'
    cols = {k: [] for k in ('cs', 'ex', 've', 'cens', 'tid', 'pa', 'ps')}
    toff, span, rz, rd, cst = [0], [], [], [], []
    for j, e in enumerate(recs):
        row = safe_row(e); sp = [tuple(map(int, s)) for s in row['step_token_spans']]
        assert len(sp) == off[j + 1] - off[j], (uids[j], len(sp))
        V = validate_telemetry(row).astype(np.float64); T = len(V)
        ids, lp = E._topk(row)
        x, cens, diag = token_calibration(lp, ids, np.asarray(row['gen_token_ids']), np.asarray(row['token_spilled_energies']))
        ps = np.full(T, -1)
        for a, b in sp:
            ps[a:b] = np.arange(b - a)
        cols['cs'].append(V[:, CS_COL].astype(np.float32)); cols['ex'].append(x[:, 2].astype(np.float32))
        cols['ve'].append(diag[:, 1].astype(np.float32)); cols['cens'].append(cens)
        cols['tid'].append(np.asarray(row['gen_token_ids'], np.int32)); cols['pa'].append(np.arange(T, dtype=np.int32))
        cols['ps'].append(ps.astype(np.int32))
        toff.append(toff[-1] + T); span += sp
        nes = np.array([s for s in sp if s[1] > s[0]], int)
        r = np.full(len(sp), np.nan); d = np.full(len(sp), np.nan); c = np.full(len(sp), np.nan)
        m = np.array([b > a for a, b in sp])
        r[m] = E.realized_z(row, nes); d[m] = E.realized_drv(row, nes)
        c[m] = [np.sort(V[a:b, CS_COL])[-min(10, b - a):].mean() for a, b in nes]
        rz.append(r); rd.append(d); cst.append(c)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    rz, rd, cst = map(np.concatenate, (rz, rd, cst))
    gate = {}
    for nm, mine, ref in (('realized_z', rz, F['step5'][:, 0]), ('realized_drv', rd, F['step5'][:, 1]), ('cs_top10', cst, F['stats'][:, 2, 0])):
        d = np.abs(mine[ne] - ref[ne]); gate[nm] = float(np.inf if np.isnan(d).any() else d.max())   # NaN fails (was nanmax)
    status = 'PASS' if max(gate.values()) <= 1e-5 else 'FAIL'
    info = dict(raw=str(raw_p), steps=str(steps_p), records=len(recs), tokens=int(toff[-1]), steps_total=len(span),
                n_failed=n_failed, pre_empty=len(pre_empty), gate=gate, status=status, seconds=round(time.perf_counter() - t0, 1))
    np.savez_compressed(out_p, uids=uids, step_off=off, nonempty=ne, tok_off=np.array(toff), span=np.array(span, np.int32),
                        rz_base=rz, rd_base=rd, cs_base=cst, info=json.dumps(info), **out)
    print(json.dumps(info)); assert status == 'PASS', gate


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]))
