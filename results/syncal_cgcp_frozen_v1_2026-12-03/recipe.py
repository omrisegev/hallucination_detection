"""SynCal-corrected-global-cp-v1: the frozen recipe, standalone (numpy and scipy only).

Frozen on 2026-12-03 at Omri's request. It is the `corrected_global_change_point` arm of Step 534
(results/ssl_corrected_global_score_v1_2026-12-01). freeze.py checks that this file, applied with PARAMS_<bench>.npz,
reproduces that arm's frozen dev and test predictions. The spec is in RECIPE.md.

Input per answer: the step telemetry of the 7B scoring model in the STEPS format (stats [S, 11, 4], step5 [S, 5],
digit_active [S, 3], nonempty [S], offsets). The recipe reads no correctness field.

Every function below copies the semantics of the code Step 534 ran (source named per function; loops kept, because
GAP is sensitive to 1e-16 changes).
"""
import numpy as np
from scipy.special import ndtri

RECIPE_ID = 'SynCal-corrected-global-cp-v1'
BENCHES = ('processbench', 'prmbench')
TOK11 = ['q15_H1', 'q15_VE1', 'chosen_surprisal', 'logprob_margin', 'true_tail50', 'energy_level',
         'energy_innovation', 'top15_turnover', 'top50_js', 'dominant_freq16', 'bocpd_p0']
STEP5 = ['realized_z', 'realized_drv', 'digit_alternative', 'digit_spread', 'digit_alternative_innovation']
N16 = TOK11 + STEP5
DIG = N16[13:]
TRIO = {'chosen_surprisal': 2, 'realized_z': 11, 'realized_drv': 12}
CAP = 9                      # step positions above 9 share the table entry of position 9


# ------------------------------------------------------------------ pool and readout (ssl_data.readout, run.py full_pool)
def counts(flags, off):
    return np.add.reduceat(flags.astype(int), off[:-1])


def positions(off):
    return np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off))


def pool(bench, offsets, nonempty, stats, step5, digit_active, answers=None):
    """Select answers (default: all). ProcessBench drops empty steps; PRMBench keeps them (filled in readout)."""
    nonempty = np.asarray(nonempty).astype(bool)
    lengths = np.diff(offsets)
    assert np.all(lengths > 0), 'every answer has at least one step'
    answers = np.ones(len(lengths), bool) if answers is None else np.asarray(answers, bool)
    keep = nonempty if bench == 'processbench' else np.ones_like(nonempty)
    mask = np.repeat(answers, lengths) & keep
    off = np.r_[0, np.cumsum(counts(keep, offsets)[answers])]
    original_index = (np.arange(offsets[-1]) - np.repeat(offsets[:-1], lengths))[mask]
    return dict(bench=bench, off=off, nonempty=nonempty[mask], hard=np.asarray(stats)[mask].astype(float),
                step5=np.asarray(step5)[mask].astype(float), act=np.asarray(digit_active)[mask].astype(bool),
                original_index=original_index)


def fill_empty_answer_mean(V, off, nonempty):
    """ssl_lib.fill_empty_answer_mean: empty steps (PRMBench only) get the answer's mean of that column."""
    V = V.copy()
    for a, b in zip(off[:-1], off[1:]):
        ne = nonempty[a:b]
        if ne.all() or not ne.any():
            if not ne.any():
                V[a:b] = 0.
            continue
        V[a:b][~ne] = np.nanmean(V[a:b][ne], 0)
    return V


def readout(p):
    """ssl_data.readout (hard top10 token readout): 11 token channels then the 5 step channels."""
    tok = p['hard'][:, :, 0].copy()
    if p['bench'] == 'prmbench' and not p['nonempty'].all():
        tok[~p['nonempty']] = np.nan
        tok = fill_empty_answer_mean(tok, p['off'], p['nonempty'])
    return np.column_stack([tok, p['step5']])


# ------------------------------------------------------------------ head 1: within-answer score and GAP (ssl_lib)
def answer_z(s, off):
    out = np.zeros(len(s))
    for a, b in zip(off[:-1], off[1:]):
        v = s[a:b]
        out[a:b] = (v - v.mean()) / max(v.std(), 1e-8)
    return out


def gap_counts(z, off):
    k = []
    for a, b in zip(off[:-1], off[1:]):
        m = b - a
        if m == 1:
            k.append(1)
            continue
        if m == 0:
            k.append(0)
            continue
        zz = np.sort(z[a:b])[::-1]
        km = min(int(np.ceil(m / 2)), m - 1)
        k.append(int(np.argmax(zz[:km] - zz[1:km + 1]) + 1))
    return np.array(k)


def topk_flags(s, off, k):
    k = np.broadcast_to(np.asarray(k, int), (len(off) - 1,))
    f = np.zeros(off[-1], bool)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        kk = int(min(max(k[j], 0), b - a))
        if kk:
            f[a + np.argsort(-s[a:b], kind='stable')[:kk]] = True
    return f


def gap_flags(s, off):
    z = answer_z(s, off)
    return topk_flags(z, off, gap_counts(z, off))


def answer_z_masked(x, off, m):
    z = np.zeros(len(x))
    for a, b in zip(off[:-1], off[1:]):
        ii = np.flatnonzero(m[a:b]) + a
        if not len(ii):
            continue
        xs = x[ii]
        mu = xs.mean()
        sd = xs.std()
        z[ii] = 0 if sd <= 1e-12 else (xs - mu) / sd
    return z


def channel_mask(raw16, act, j):
    name = N16[j]
    return act[:, DIG.index(name)] if name in DIG else np.ones(len(raw16), bool)


def r0_cols(raw16, act, off):
    """Per-answer z of each channel; digit channels over digit-active steps only (0 elsewhere)."""
    return np.column_stack([answer_z_masked(raw16[:, j], off, channel_mask(raw16, act, j)) for j in range(16)])


# ------------------------------------------------------------------ head 2: global score (ssl_lib.RankGauss)
def rankgauss_refs(raw16, act):
    """Sorted reference values per channel (digit channels: active steps only). Fitted on dev; frozen in PARAMS."""
    return [np.sort(raw16[channel_mask(raw16, act, j) & np.isfinite(raw16[:, j]), j]) for j in range(16)]


def rankgauss(raw16, act, refs):
    out = np.zeros(raw16.shape)
    for j in range(16):
        m = channel_mask(raw16, act, j)
        r = refs[j]
        x = raw16[m, j]
        mid = (np.searchsorted(r, x, 'left') + np.searchsorted(r, x, 'right')) / 2.
        out[m, j] = ndtri(np.clip(mid / len(r), .5 / len(r), 1 - .5 / len(r)))
    return out


# ------------------------------------------------------------------ change 1: the step-position correction (transforms.py)
def position_table(raw16, off):
    """Per position (capped at CAP), the median of the answer-z of each trio channel. Fitted on dev; frozen in PARAMS."""
    b = np.minimum(positions(off), CAP)
    out = {}
    for name, j in TRIO.items():
        x = np.asarray(raw16[:, j], float)
        z = answer_z_masked(x, off, np.isfinite(x))
        out[name] = {int(k): float(np.median(z[b == k])) for k in np.unique(b)}
    return out


def center_trio(raw16, off, table):
    """transforms.pos_center_table on the trio columns: answer-z minus the table entry of the step's position."""
    corrected = raw16.copy()
    b = np.minimum(positions(off), CAP)
    for name, j in TRIO.items():
        x = np.asarray(raw16[:, j], float)
        z = answer_z_masked(x, off, np.isfinite(x))
        corrected[:, j] = z - np.array([table[name].get(int(k), 0.) for k in b])
    return corrected


# ------------------------------------------------------------------ change 2: SynCal's count (Step 534 run.py)
def units(bench, flags, off):
    """Flagged answers (ProcessBench) or flagged steps (PRMBench)."""
    return int((counts(flags, off) > 0).sum()) if bench == 'processbench' else int(flags.sum())


def answer_max(gap, score, off):
    values = np.full(len(off) - 1, -np.inf)
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        assert gap[a:b].any(), 'every answer has at least one GAP candidate'
        values[i] = score[a:b][gap[a:b]].max()
    return values


def transfer(bench, gap, score, k, off):
    """Midpoint between the k-th and (k+1)-th largest unit values. No labels."""
    values = answer_max(gap, score, off) if bench == 'processbench' else score[gap]
    ordered = np.sort(values)[::-1]
    tau = float((ordered[k - 1] + ordered[k]) / 2)
    flags = gap & (score > tau)
    return tau, flags, dict(k=int(k), achieved=units(bench, flags, off), tie=bool(ordered[k - 1] == ordered[k]))


# ------------------------------------------------------------------ change 3: the change point (Step 530 agentP1 V1)
def change_point(scores):
    """The cp_split objective, with the first maximizing split."""
    length = len(scores)
    if length < 2:
        return 0
    cumulative = np.cumsum(scores)
    left_count = np.arange(1, length)
    right_count = length - left_count
    left_mean = cumulative[:-1] / left_count
    right_mean = (cumulative[-1] - cumulative[:-1]) / right_count
    scaled_shift = np.sqrt(left_count * right_count / length) * (right_mean - left_mean)
    return int(np.argmax(scaled_shift)) + 1


def change_point_flags(kept, score, tau, off):
    """Add t* when it precedes the earliest kept flag and its score passes the threshold. Never opens an answer."""
    out = kept.copy()
    for a, b in zip(off[:-1], off[1:]):
        flagged = np.flatnonzero(kept[a:b])
        if flagged.size == 0:
            continue
        t = change_point(score[a:b])
        if t < flagged[0] and score[a + t] > tau:
            out[a + t] = True
    return out


def first_flag(flags, off):
    """ProcessBench prediction: index of the first flagged step in the pool, -1 when the answer has none."""
    pred = np.full(len(off) - 1, -1)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        f = np.flatnonzero(flags[a:b])
        if len(f):
            pred[j] = int(f[0])
    return pred


# ------------------------------------------------------------------ the recipe
def load_params(path):
    with np.load(path, allow_pickle=False) as z:
        p = {k: z[k] for k in z.files}
    table = {}
    for name in TRIO:
        values, present = p[f'table_{name}'], p[f'table_{name}_present'].astype(bool)
        table[name] = {int(k): float(values[k]) for k in np.flatnonzero(present)}
    refs0 = [p[f'ref_original_{j}'] for j in range(16)]
    refsc = [p[f'ref_corrected_{j}'] if N16[j] in TRIO else refs0[j] for j in range(16)]
    return dict(bench=str(p['bench']), tau=float(p['tau']), weights1=p['weights1'], weights2=p['weights2'],
                weights_corrected=p['weights_corrected'], table=table, refs_original=refs0, refs_corrected=refsc)


def apply(p, params):
    """Run the frozen recipe on a pool. Returns the candidate's flags and every intermediate the freeze checks."""
    bench, off, act = p['bench'], p['off'], p['act']
    assert bench == params['bench']
    raw = readout(p)
    s1 = r0_cols(raw, act, off) @ params['weights1']                     # SynCal head 1, unchanged
    gap = gap_flags(s1, off)
    score_original = rankgauss(raw, act, params['refs_original']) @ params['weights2']
    syncal = gap & (score_original > params['tau'])                       # frozen SynCal
    k = units(bench, syncal, off)
    corrected = center_trio(raw, off, params['table'])                    # change 1
    score_corrected = rankgauss(corrected, act, params['refs_corrected']) @ params['weights_corrected']
    tau_c, flags_cg, info = transfer(bench, gap, score_corrected, k, off)  # change 2
    flags = change_point_flags(flags_cg, score_corrected, tau_c, off)     # change 3
    out = dict(gap=gap, score_original=score_original, syncal_frozen=syncal, score_corrected=score_corrected,
               corrected_global=flags_cg, corrected_global_change_point=flags, k=k, tau_corrected=tau_c,
               transfer=info)
    if bench == 'processbench':
        pred = first_flag(flags, off)
        out['prediction_pool_index'] = pred
        out['prediction'] = np.where(pred >= 0, p['original_index'][off[:-1] + np.maximum(pred, 0)], -1)
    return out
