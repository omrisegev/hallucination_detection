"""Seam-mask experiment (2026-12-20): rebuild the STEPS tables of the one SSL experiment from the raw C-run pickles,
for two arms in one pass. CPU, no labels.

BASE  the unchanged builder (results/ssl_one_experiment_v1/extract_steps.py token side + external_banks_v4 step side:
      realized_z, realized_drv, digit_alternative/spread/alternative_innovation, digit_active), written with index lists
      so that the same code serves both arms. Parity gate vs the stored STEPS_<bench>_C.npz (<= 1e-5).
FIX   two changes only:
      1. seam mask: seam[t] = (top-1 id of the scoring model at token t decodes to a string with a newline) AND
         (provided token t has no newline). Every token series is computed on the full trace as before; at the step
         readout the seam tokens are dropped from the step's token set (a step whose tokens are all seams is kept
         unchanged). Same rule for all channels of the table: 11 token channels (top-48 sorted, top10/mean/median/p90),
         realized_z sufficient statistics, realized_drv rises, digit channels.
      2. no despike: realized_z = answer-standardized pooled z (masked_answer_standardize) WITHOUT despiked_chosen_token_z's
         step-0 replacement and second standardization.
Token indices are those of the masked row (mask1 drops the forced first token), so masked token j = raw token j+1.

    python build_steps.py <bench> <raw.pkl> <stored STEPS.npz> <out FIX STEPS.npz> <tokenizer.json> [--limit N] [--workers W]
"""
import argparse, json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'results/bench_gap_diagnosis_v1/readout_alternatives'))
from extract_readouts import mask_like_builders, safe_row  # noqa: E402
from spectral_utils.external_generalization.fusion import validate_telemetry  # noqa: E402
from spectral_utils.external_generalization._bank11.claude_feature_bank_v1 import FEATURE_NAMES  # noqa: E402
from spectral_utils.external_generalization._bank11.chosen_token_calibration import token_calibration, step_z_readouts  # noqa: E402
from spectral_utils import external_banks_v4 as E  # noqa: E402
from spectral_utils.digit_feature_family import token_family  # noqa: E402

TOPK = 48
CS = list(FEATURE_NAMES).index('chosen_surprisal')
NL = None


def newline_table(tok_path):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(tok_path)); n = tk.get_vocab_size(with_added_tokens=True)
    return np.array(['\n' in tk.decode([i], skip_special_tokens=False) for i in range(n)], bool)


def _init(nl):
    global NL
    NL = nl


def suff(x, cens, diag, idx):
    return np.array([len(idx), x[idx, 3].sum(), x[idx, 1].sum(), x[idx, 2].sum(), diag[idx, 1].sum(), cens[idx].sum()])


def arm_tables(V, x, cens, diag, rises, live, dval, dact, sets):
    """sets: list of token index arrays (one per step). Returns top, stats, rz_raw (pooled z), rd, dig, dav."""
    S = len(sets); top = np.full((S, 11, TOPK), np.nan, np.float32); st = np.full((S, 11, 4), np.nan, np.float32)
    stats = np.zeros((S, 6)); rd = np.zeros(S); dig = np.zeros((S, 3)); dav = np.zeros((S, 3), bool)
    for i, idx in enumerate(sets):
        v = V[idx]; s = -np.sort(-v, axis=0); n = len(idx)
        top[i, :, :min(n, TOPK)] = s[:TOPK].T
        st[i, :, 0] = s[:min(10, n)].mean(0); st[i, :, 1] = v.mean(0); st[i, :, 2] = np.median(v, axis=0)
        st[i, :, 3] = np.percentile(v, 90, axis=0)
        stats[i] = suff(x, cens, diag, idx)
        if rises is not None:
            seg = rises[idx]; k = min(E.WORST_M, len(seg))
            rd[i] = np.partition(seg, len(seg) - k)[-k:].mean()
        for j in range(3):
            xx = dval[idx, j][dact[idx, j]]
            if len(xx):
                k = min(2, len(xx)); dig[i, j] = np.partition(xx, -k)[-k:].mean(); dav[i, j] = True
    z = step_z_readouts(stats)[:, 2]
    return top, st, z, rd, dig, dav


def one(item):
    uid, row = item
    sp = [tuple(map(int, s)) for s in row['step_token_spans']]
    assert all(b > a for a, b in sp), (uid, 'empty step')
    V = validate_telemetry(row).astype(np.float64)
    ids, lp = E._topk(row); gen = np.asarray(row['gen_token_ids'])
    x, cens, diag = token_calibration(lp, ids, gen, np.asarray(row['token_spilled_energies']))
    # realized_drv rises on the full trace (derivative_step_readout, chosen_surprisal column)
    rises = None
    if len(V) >= 2:
        col = V[:, CS]
        if np.isfinite(col).all() and col.std() > 1e-12:
            sm = E.ema(V[:, [CS]], E.EMA_WINDOW)[:, 0]
            rises = np.maximum(np.diff(sm, prepend=sm[:1]), 0.)
    dval, dact, _ = token_family(ids, lp, E.DIGIT_IDS)
    top1 = ids[:, 0]
    seam = NL[top1] & ~NL[gen]
    sets_b = [np.arange(a, b) for a, b in sp]
    sets_f = []
    for a, b in sp:
        idx = np.arange(a, b); k = idx[~seam[a:b]]
        sets_f.append(k if len(k) else idx)
    tb = arm_tables(V, x, cens, diag, rises, None, dval, dact, sets_b)
    tf = arm_tables(V, x, cens, diag, rises, None, dval, dact, sets_f)
    off1 = np.array([0, len(sp)])
    rz_b = E.despiked_chosen_token_z(np.array([suff(x, cens, diag, s) for s in sets_b]), off1)
    rz_f = E.masked_answer_standardize(tf[2][:, None], np.isfinite(tf[2])[:, None], off1)[:, 0]
    # reference values of the unchanged functions (contiguous spans) for an internal check of the index-list code
    nes = np.array(sp, int)
    ref_rz = E.realized_z(row, nes); ref_rd = E.realized_drv(row, nes)
    ref_dg, ref_da = E.digit_step_features(row, nes)
    internal = max(np.abs(ref_rz - rz_b).max(), np.abs(ref_rd - tb[3]).max(), np.abs(ref_dg - tb[4]).max(),
                   float((ref_da != tb[5]).any()))
    seam_step = np.array([seam[a:b].sum() for a, b in sp]); ntok = np.array([b - a for a, b in sp])
    agree = float((top1 == gen).mean())
    return uid, dict(b=(tb[0], tb[1], np.column_stack([rz_b, tb[3], tb[4]]), tb[5]),
                     f=(tf[0], tf[1], np.column_stack([rz_f, tf[3], tf[4]]), tf[5]),
                     seam_step=seam_step, ntok=ntok, internal=internal, agree=agree, ntokens=len(gen),
                     allseam=int(sum(seam[a:b].all() for a, b in sp)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bench'); ap.add_argument('raw', type=Path); ap.add_argument('stored', type=Path)
    ap.add_argument('out', type=Path); ap.add_argument('tok', type=Path)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args(); t0 = time.perf_counter()
    nl = newline_table(a.tok)
    raw = pickle.load(open(a.raw, 'rb'))
    masked, n_failed, pre_empty = mask_like_builders(raw); del raw
    recs = sorted(masked.values(), key=lambda e: str(e['idx'])); del masked
    F = np.load(a.stored); suids = F['uids'].astype(str); soff = F['offsets'].astype(np.int64)
    assert [str(e['idx']) for e in recs] == list(suids), 'record order differs from stored STEPS'
    n = len(recs) if not a.limit else a.limit
    jobs = [(str(e['idx']), safe_row(e)) for e in recs[:n]]
    del recs
    print('loaded', n, 'records', round(time.perf_counter() - t0, 1), 's', flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(nl,)) as ex:
        res = dict(ex.map(one, jobs, chunksize=8))
    del jobs
    uids = list(suids[:n]); rows = slice(0, soff[n])
    cat = lambda arm, k: np.concatenate([res[u][arm][k] for u in uids])
    B = [cat('b', k) for k in range(4)]; Fx = [cat('f', k) for k in range(4)]
    # parity gate: BASE rebuild vs stored
    par = {}
    par['top'] = float(np.nanmax(np.abs(B[0] - F['top'][rows])))
    par['top_nan_pattern_equal'] = bool((np.isnan(B[0]) == np.isnan(F['top'][rows])).all())
    par['stats'] = float(np.nanmax(np.abs(B[1] - F['stats'][rows])))
    for j, nm in enumerate(['realized_z', 'realized_drv', 'digit_alternative', 'digit_spread', 'digit_alternative_innovation']):
        par[nm] = float(np.abs(B[2][:, j] - F['step5'][rows][:, j]).max())
    par['digit_active_equal'] = bool((B[3] == F['digit_active'][rows]).all())
    par['internal_index_vs_contiguous'] = float(max(res[u]['internal'] for u in uids))
    num = [v for k, v in par.items() if isinstance(v, float)]
    status = 'PASS' if max(num) <= 1e-5 and par['top_nan_pattern_equal'] and par['digit_active_equal'] else 'FAIL'
    # seam shares by step index
    pos = np.concatenate([np.arange(len(res[u]['ntok'])) for u in uids])
    ss = np.concatenate([res[u]['seam_step'] for u in uids]); nt = np.concatenate([res[u]['ntok'] for u in uids])
    share = {int(p): dict(share_pct=round(100 * ss[pos == p].sum() / nt[pos == p].sum(), 3),
                          steps=int((pos == p).sum()), steps_with_seam_pct=round(100 * float((ss[pos == p] > 0).mean()), 2))
             for p in range(6)}
    share['all'] = dict(share_pct=round(100 * ss.sum() / nt.sum(), 3), steps=int(len(ss)),
                        steps_with_seam_pct=round(100 * float((ss > 0).mean()), 2))
    agree = float(np.average([res[u]['agree'] for u in uids], weights=[res[u]['ntokens'] for u in uids]))
    info = dict(bench=a.bench, raw=str(a.raw), stored=str(a.stored), records=n, steps=int(soff[n]), parity=par,
                parity_status=status, seam_share_by_step=share, gen_eq_top1_token_share=round(agree, 4),
                steps_all_seam_kept_unchanged=int(sum(res[u]['allseam'] for u in uids)),
                n_failed=n_failed, pre_empty=len(pre_empty), seconds=round(time.perf_counter() - t0, 1))
    print(json.dumps(info, indent=1), flush=True)
    if a.limit:
        return
    if status != 'PASS':
        sys.exit(3)
    # 'gate' is carried from the stored table (same token spans/records); our own parity result is in seam_build
    finfo = dict(json.loads(str(F['info'])), arm='FIX seam mask + no despike', built_by='seam_mask_2026-12-20/build_steps.py',
                 seam_build=info)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, uids=F['uids'], offsets=F['offsets'], nonempty=F['nonempty'], ntok=F['ntok'], nchar=F['nchar'],
                        top=Fx[0], stats=Fx[1], stat_names=F['stat_names'], step5=Fx[2].astype(np.float32),
                        digit_active=Fx[3], tok_names=F['tok_names'], step_names=F['step_names'], info=np.array(json.dumps(finfo)))
    json.dump(info, open(a.out.with_suffix('.build.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
