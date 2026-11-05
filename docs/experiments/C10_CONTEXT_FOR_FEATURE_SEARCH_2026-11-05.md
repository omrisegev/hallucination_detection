# C10: context for the feature search on the other computer (2026-11-05)

**Who this is for:** the agent on the other computer that runs the feature search on AIRCC.

**Why it exists:** branch `claude/rigorous-recipe-2026-11-04` cannot be pushed. DLP blocks the push and IT has to unblock it; do not try to get around this. So this file carries the method itself, the code that defines it, and the current numbers.

**Who does what:**
- **The other computer** screens candidates label-free (stages a and b below) and exports their per-step values.
- **The Mac** evaluates the shortlisted candidates inside C10, where the code and data are.

## 1. Task and metric

**Task:** label-free step-level error localization. For every step of a teacher-forced answer, decide whether it is wrong.

**Fitting rules:**
- One cell is one PRM on one benchmark. Every fit uses that cell only, with no pooling across PRMs or benchmarks.
- Labels are used only to score, and in labelled diagnostics.

**Metric:**
- PRMScore = 50·(F1 of the error class + F1 of the valid class), computed over the kept steps (positive = valid step, the official orientation).
- Within-AUC is the per-answer AUC, averaged over answers that contain both classes.
- On Socratic, empty steps count as "predicted incorrect", as in the official scoring.

**Cells:** 4 PRMs, always in this order: `qwen_prm_7b`, `qwen_prm_72b`, `pure_prm`, `rlhflow_prm`.
- **PRMBench** is primary: 6,969 answers, 83,371 kept steps, true step error rate .158.
- **Socratic** is the transfer check: true rate .343.

## 2. The 18 input columns

| col | name | content |
|---|---|---|
| 0 | zPRM | per-answer z of the PRM error score. The anchor: never reoriented. |
| 1 | rawPRM | PRM error probability 1−reward, globally standardized. It has a fixed **absolute** vote, p > .5. |
| 2 | q15_H1 | entropy of the top-15 distribution |
| 3 | q15_VE1 | varentropy, top-15 |
| 4 | chosen_surprisal | −log p of the provided token |
| 5 | logprob_margin | top1 − provided-token logprob |
| 6 | true_tail50 | mass outside the top 50 |
| 7 | energy_level | |
| 8 | energy_innovation | |
| 9 | top15_turnover | top-15 identity turnover between adjacent tokens |
| 10 | top50_js | adjacent normalized-top50 Jensen-Shannon |
| 11 | dominant_freq16 | |
| 12 | bocpd_p0 | |
| 13 | realized_z | |
| 14 | realized_drv | |
| 15–17 | digit_alternative, digit_spread, digit_alternative_innovation | digit channels (kept by Omri's decision of 2026-09-30) |

Columns 2–17 are step aggregates of token telemetry. Each is z-scored inside its answer.

**How the columns are represented:**
- **PRMBench headline, "R1":** each telemetry column is `answer_z(rank_gauss(raw))`. rank_gauss ranks over the whole cell and then maps the ranks to normal quantiles.
- **Socratic, "R0":** the stored answer-z channels.

**Requirement for a new candidate column:** it enters the same way, as a per-answer z of its step value. It needs no sign of its own: C10 orients it (step 2 of the pipeline below).

## 3. The C10 pipeline, step by step

1. **Partition into groups (L-SML).** `s, g = L-SML(X, anchor=X[:,0])`, using `lsml_continuous_guarded` in `spectral_utils/fusion_utils.py`. That function exists on remote branches, for example `origin/claude/status-report-verification-2026-10-29`. L-SML (Jaffe et al. 2016) partitions the 18 columns into K groups that are conditionally dependent inside a group and conditionally independent between groups. It also returns a fused score s, which C10 uses only for orientation.
2. **Orientation.** Every column j > 0 is negated if corr(x_j, s) < 0, so that higher means more likely an error.
3. **Member votes.** Each column votes ±1 per step under the GAP rule:
   - In each answer, sort the column's z values.
   - Flag the top k, where k is the position of the largest gap among the first ceil(m/2) positions.
   - Exception: rawPRM keeps its absolute vote, p > .5.
4. **The C10 change: member signs inside groups of 3 or more.**
   - **Fit:** compute u = the off-diagonal rank-one fit of the covariance of the group's continuous members (Parisi 2014, `rank_one_offdiag`). Under Jaffe 2016, all entries of u share one sign.
   - **Global sign of u:** if the group holds col 0, u[col 0] > 0. Otherwise, choose the sign that flips the fewest members.
   - **Flip:** members with u_i < 0 are negated, and their GAP vote is recomputed.
   - **Two-member groups** keep a plain mean and majority.
5. **Group vote and group score.** The group vote is the majority of its member votes, ±1, with a tie counted as −1. The group score is the standardized mean of its oriented members.
6. **Cross-group fit (spectral, Jaffe 2015).** `spectral_binary(VG, anchor=group of col 0)` estimates psi_k, eta_k and the prevalence from the second and third moments. The DS-EM estimator is not used: Omri prefers the spectral one.
7. **Ranking.** rank = Σ_k w_k · groupscore_k, with w_k = ½(logit psi_k + logit eta_k).
8. **Count per answer.** k_a = round(Σ posterior over the answer's steps), with min k = 0. The posterior is the naive-Bayes posterior given the group votes and the spectral estimates.
9. **Flags.** In each answer, flag the k_a top-ranked steps.

**Why groups matter for adding a candidate:**
- Under Jaffe 2016 each group is one conditionally independent "voter".
- A candidate that lands inside an existing group only re-weights that group's mean.
- Information can be added only by **a new group**, i.e. a column that is conditionally independent of the existing groups given the error label.

## 4. Current C10 groups and cross weights per cell

Source: `results/rigorous_recipe_v1/orientation_c10/RESULTS.json`, `_diag.C10`; 12 of 12 cell-representations read. The weight is w_k from step 7.

**PRMBench, R1 (headline):**

| PRM | PRMScore / within-AUC | groups (weight) |
|---|---|---|
| Qwen-7B | 71.47 / .843 | level{H1,VE1,margin,tail50,energy_level} 2.21; PRM pair 1.58; **change{energy_innov,turnover,js,dom_freq,bocpd} 0.27**; digits 0.94; surprisal{chosen_surp,realized_z,realized_drv} 1.18 |
| Qwen-72B | 73.06 / .855 | digits 0.80; {realized_z,realized_drv} 1.36; PRM pair 1.49; level+chosen_surp 1.91; {dom_freq,bocpd} 0.85; **{energy_innov,turnover,js} 0.14** |
| PURE | 69.93 / .818 | level 1.75; PRM pair 1.30; **change (5) 0.60**; digits 0.82; surprisal 1.80 |
| RLHFlow | 67.20 / .782 | level+bocpd 1.82; surprisal 1.14; **change (4) 0.47**; PRM pair 0.85; digits 0.78 |

**Socratic, R0:**

| PRM | PRMScore / within-AUC | groups (weight) |
|---|---|---|
| Qwen-7B | 72.69 / .828 | **{VE1,energy_level,turnover,js,dom_freq} 0.04**; digits 0.82; {H1,chosen_surp,margin,realized_z,realized_drv} 0.93; {tail50,energy_innov,bocpd} 0.62; PRM pair 3.53 |
| Qwen-72B | 60.14 / .658 | digits 1.45; level+surp 0.90; **{turnover,js,dom_freq} 0.27**; {energy_level,energy_innov,bocpd} 1.09; PRM pair 0.68; {realized_z} 1.00 |
| PURE | 67.38 / .749 | {bocpd} 0.67; **change (4) −0.51**; surprisal 1.53; digits 0.91; PRM pair 0.98; level 1.69 |
| RLHFlow | 55.87 / .591 | level 4.47; surprisal 0.48; **change (5) 0.34**; digits 0.25; PRM pair 0.28 |

**Reference: AUTO+GAP** (the advisors' simple control), PRMScore:
- PRMBench R1: 69.87, 70.18, 69.06, 65.92;
- Socratic: 65.48, 60.41, 63.45, 57.66.

**What this shows:**
- The "change" family (energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0) is the weakest group in every cell, and negative on Socratic PURE.
- dominant_freq16 is near-binary. In raw values, 47–57% of steps sit at the lowest FFT bin (−0.0625). In the column C10 uses, 64–87% of steps are tied inside their answer.
- When it is dropped, Socratic moves by −4.89 / −0.52 / −0.90 / −2.42 PRMScore. That fragility is why a replacement is being sought.

## 5. What the screening should hand over

**Stages a and b, label-free, on AIRCC:**
- **a. Continuity, measured inside answers:** few steps tied with another step of the same answer, and few answers whose top step is tied. A global modal share is not enough. After per-answer z the tied value lands at a different place in each answer, so dominant_freq16 has a global modal share of only 0.6–1.9% on PRMBench R1, yet 64–71% of its steps are tied inside their answer, and its top step is tied in 92–96% of answers (81–87% and 99.7–99.9% on Socratic; `domfreq_replacement/TIES.json`). JS_flat16, JS_sent32 and SUR_sent8 have at most 3% tied steps.
- **b. Sign stability:** the same sign of corr with the cell's fused L-SML score s in all 8 cells, each cell fitted separately.
  - Without C10 at hand, a proxy is acceptable: the sign of corr with the cell's mean of the level channels (q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level).
  - State which proxy was used.
- **Also report** each candidate's |corr| with each level channel and with chosen_surprisal. A candidate with |r| > .7 to an existing channel will most likely join that channel's group.
- **Labels:** do NOT read labels for selection. If labelled within-AUC is reported, mark it as a labelled diagnostic.

**Export contract.** This matters: the first export of JS_flat16 / JS_sent32 / SUR_sent8 broke it.
- **One npz per cell:** `<bench>_<prm>.npz`.
- **Rows:** every step of every answer, in the order and offsets of `INPUTS_<prm>.npz` (PRMBench) or the Socratic SCORES file. `offsets` must be identical to that file's offsets.
- **Missing values:** NaN only where the token series is truly absent. Report the NaN count per cell.
- **No dropped steps:** the earlier export dropped steps in the middle of answers.
  - 15 kept steps in 3 answers for Qwen-7B and PURE;
  - 95 kept steps in 11 answers for Qwen-72B and RLHFlow;
  - example: `circular_circular_prm_train_p1_227` lost positions 7, 11, 13, 17, 19, 23, 25, 29, 33, 39.
- **Keys:** `ids`, `offsets`, then one array per feature, raw (unoriented).
- **Manifest:** a `MANIFEST.json` with sha256, feature definitions (token series, window, aggregation) and the label-free screening table.
- **Upload:** via rclone to `gdrive:hallucination_detection/cluster_results/<new_dir>/`.

**What the Mac runs** on each shortlisted feature, per cell:
- **Arms:** REPLACE (in place of dominant_freq16) and ADD (as a 19th column), plus DROP as a bridge.
- **Measured:** PRMScore and within-AUC against C10 with a paired bootstrap (2,000 draws; Socratic grouped by source problem). Also the new partition, the group the candidate joins, and the cross weights.
- **Fragility:** removing the new column, with Socratic movement as the stability check.

## 6. Code

Sections 6.1–6.6 are copied from the Mac working tree.
- **On remote branches:** branch `origin/claude/status-report-verification-2026-10-29` has the helper files, byte-identical to this tree: `evaluate_collection.py`, `stage7_hygiene.py`, `stage8_auto_forced_k.py`, `binary_view_estimation.py` and `fusion_utils.py`. It does **not** have 6.1 and 6.2 (`orientation_c10/run.py`, `within_group_sml/run.py`, `rr_common.py`), nor `spectral_count_v1/spec_count.py` (the `posterior` function in 6.5).
- **Where 6.3–6.6 live:**
  - `results/prm_boost_collection_v1/evaluate_collection.py` (E);
  - `results/prm_boost_math_rigor_v1/stage7_hygiene.py` and `stage8_auto_forced_k.py` (S8);
  - `spectral_utils/binary_view_estimation.py` (M).

### 6.1 C10 itself (`results/rigorous_recipe_v1/orientation_c10/run.py`)

```python
def group_flips(Xk, local_anchor, s):
    """Members of one group (n x m, m >= 3, C4-oriented continuous columns) whose sign in the group's rank-one fit
    disagrees with the group. Returns (flip mask, u with the chosen global sign)."""
    u = rank_one_offdiag(np.cov(Xk.T), anchor=local_anchor if local_anchor is not None else 0)
    if local_anchor is None:
        neg, pos = int((u < 0).sum()), int((u > 0).sum())
        if neg > pos:
            u = -u
        elif neg == pos:
            sgn = np.where(u < 0, -1., 1.)
            if np.corrcoef(Xk @ sgn / len(sgn), s)[0, 1] < 0:
                u = -u
    return u < 0, u


def method_c10(c, X, ab, flip=True):
    off = c.off
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    groups = np.unique(g[g >= 0]); ag = None
    VG, XG, info = [], [], {}
    for k in groups:
        idx = np.flatnonzero(g == k)
        if len(idx) >= 3:
            la = int(np.flatnonzero(idx == 0)[0]) if 0 in idx else None
            fl, u = group_flips(Xo[:, idx], la, s)
            if flip and fl.any():
                for col in idx[fl]:
                    Xo[:, col] = -Xo[:, col]
                    V[:, col] = -V[:, col] if col in ab else np.where(S8.gap_flags(c, Xo[:, col]), 1., -1.)
        Vk, Xk = V[:, idx], Xo[:, idx]
        if 0 in idx: ag = len(VG)
        vote = np.where(Vk.mean(1) > 0, 1., -1.); xs = Xk.mean(1)
        VG.append(vote); XG.append((xs - xs.mean()) / xs.std())
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    rank = XG @ W.lw(sp['psi'], sp['eta'])
    ksum = np.add.reduceat(P, off[:-1])
    F0 = E.topk_flags(rank, off, np.rint(ksum).astype(int))          # min k = 0 (the adopted version)
    return dict(rank=rank, F0=F0, prev=float(sp['prevalence']), cross_w=W.lw(sp['psi'], sp['eta']), g=g)
```

(The diagnostic bookkeeping of the original is trimmed here; the computation is unchanged.)

### 6.2 Inputs, votes and L-SML call (`rr_common.py`, `within_group_sml/run.py`)

```python
def lsml(X, anchor):                       # rr_common
    s, d = S8.fit(X, anchor=anchor)
    return s, np.asarray(d['c'], int), d

def votes(cell, X, s, absolute):           # rr_common; +1 = error
    V = np.empty(X.shape)
    for j in range(X.shape[1]):
        if j in absolute:
            V[:, j] = np.where(absolute[j], 1., -1.); continue
        x = X[:, j]
        if j > 0 and np.corrcoef(x, s)[0, 1] < 0:
            x = -x
        V[:, j] = np.where(S8.gap_flags(cell.c, x), 1., -1.)
    return V

def build_R1(cell):                        # rr_common; PRMBench headline representation
    Zr = np.column_stack([E.answer_z(cell.G16[:, j], cell.off) for j in range(16)])   # G16 = global rank->normal of raw channels
    X = np.column_stack([cell.zp, (cell.rawp - cell.rawp.mean()) / cell.rawp.std(), Zr])
    return X, {1: cell.rawp > .5}

def lw(psi, eta):                          # within_group_sml/run.py
    psi, eta = np.clip(psi, 1e-3, 1 - 1e-3), np.clip(eta, 1e-3, 1 - 1e-3)
    return .5 * (np.log(psi / (1 - psi)) + np.log(eta / (1 - eta)))

def load(bench, prm, rep):                 # within_group_sml/run.py
    if bench == 'prmbench':
        cell = C.Cell(prm)
        if rep == 'R1':
            X, ab = C.build_R1(cell)
        else:
            X = np.column_stack([cell.zp, (cell.rawp - cell.rawp.mean()) / cell.rawp.std(), cell.Z]); ab = {1: cell.rawp > .5}
        return cell.c, cell.ans_eval, X, ab, None
    c = E.load('socratic', prm); c.groups = np.array([u.split(':')[-1] for u in c.ids])
    _, ans_eval = K.eval_rows(c, 'socratic')
    Z = E.channels(c, 'N16'); zp = E.answer_z(c.arms[K.prm_arm(c)], c.off); raw = c.arms['PRMPROB']
    X = np.column_stack([zp, (raw - raw.mean()) / raw.std(), Z])
    return c, ans_eval, X, {1: raw > .5}, c.keep
```

### 6.3 L-SML fit (`stage8_auto_forced_k.py`)

```python
def fit(V, groups=None, anchor=None, K_range=None):
    kw = {} if K_range is None else {'K_range': K_range}
    s, d = K.lsml_continuous_guarded(*[V[:, j] for j in range(V.shape[1])], groups=groups, **kw)
    s = np.asarray(s, float); ref = V[:, 0] if anchor is None else anchor
    flip = np.corrcoef(s, ref)[0, 1] < 0
    return (-s if flip else s), d
```

`lsml_continuous_guarded` is in `spectral_utils/fusion_utils.py`, line 1197. It drops constant views, then calls `lsml_continuous`, which uses `detect_dependent_groups` for the partition. A candidate's group is `d['c']`.

### 6.4 GAP votes and flags (`evaluate_collection.py`, `stage7_hygiene.py`)

```python
def answer_z(s, off):          # per-answer loop on purpose: GAP ties are exact for quantized PRM rewards
    out = np.zeros(len(s))
    for a, b in zip(off[:-1], off[1:]):
        v = s[a:b]; out[a:b] = (v - v.mean()) / max(v.std(), 1e-8)
    return out

def gap_counts(z, off):
    k = []
    for a, b in zip(off[:-1], off[1:]):
        m = b - a
        if m == 1: k.append(1); continue
        zz = np.sort(z[a:b])[::-1]; km = min(int(np.ceil(m / 2)), m - 1)
        k.append(int(np.argmax(zz[:km] - zz[1:km + 1]) + 1))
    return np.array(k)

def topk_flags(s, off, k):
    k = np.broadcast_to(np.asarray(k, int), (len(off) - 1,))
    f = np.zeros(off[-1], bool)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        kk = int(min(max(k[j], 0), b - a))
        if kk: f[a + np.argsort(-s[a:b], kind='stable')[:kk]] = True
    return f

def gap_flags(c, s):
    z = answer_z(s, c.off)
    return topk_flags(z, c.off, gap_counts(z, c.off))
```

### 6.5 Spectral cross fit and posterior (`binary_view_estimation.py`, `spectral_count_v1/spec_count.py`)

```python
def rank_one_offdiag(S, anchor=0, iters=500):
    """u with S_ij ~= u_i u_j off the diagonal (iterated diagonal replacement); sign fixed by u[anchor] > 0."""
    S = np.asarray(S, float); off = ~np.eye(len(S), dtype=bool)
    M = np.where(off, S, 0.); w, V = np.linalg.eigh(M); u = V[:, -1] * np.sqrt(max(w[-1], 0.))
    for _ in range(iters):
        M = np.where(off, S, np.outer(u, u)); w, V = np.linalg.eigh(M)
        u_new = V[:, -1] * np.sqrt(max(w[-1], 0.))
        if u_new @ u < 0: u_new = -u_new
        if np.max(np.abs(u_new - u)) < 1e-12: u = u_new; break
        u = u_new
    if u[anchor] < 0: u = -u
    return u

def spectral_binary(V, anchor=0):
    """Jaffe 2015: psi, eta, prevalence for +-1 votes (+1 = error), from 2nd and 3rd moments."""
    V = np.asarray(V, float); mu = V.mean(0); Xc = V - mu
    S = Xc.T @ Xc / len(V); u = rank_one_offdiag(S, anchor)
    T = third_moments(Xc); i, j, k = distinct_triples(V.shape[1])      # T[i,j,k] = mean(c_i c_j c_k), i<j<k
    P = u[i] * u[j] * u[k]; t = T[i, j, k]
    s = float(t @ P / (P @ P)) if P @ P > 0 else 0.
    b = -s / np.sqrt(s * s + 4); delta = u / np.sqrt(1 - b * b)
    psi = np.clip((1 + delta + mu - delta * b) / 2, 0, 1)
    eta = np.clip((1 + delta - mu + delta * b) / 2, 0, 1)
    return dict(u=u, b=b, prevalence=(1 + b) / 2, delta=delta, psi=psi, eta=eta)

def posterior(V, psi, eta, prev):
    psi, eta = np.clip(psi, 1e-4, 1 - 1e-4), np.clip(eta, 1e-4, 1 - 1e-4)
    lo = np.full(len(V), np.log(prev / (1 - prev)))
    for j in range(V.shape[1]):
        lo += np.where(V[:, j] > 0, np.log(psi[j] / (1 - eta[j])), np.log((1 - psi[j]) / eta[j]))
    return 1 / (1 + np.exp(-lo))
```

### 6.6 Scoring and bootstrap (`evaluate_collection.py`, `stage8_auto_forced_k.py`)

```python
DRAWS, SEED_PB, SEED_EXT = 2000, 20261013, 20261018

def boot_weights(c, seed=None):       # resample source groups (Socratic: source problem)
    u, inv = np.unique(c.groups, return_inverse=True)
    rng = np.random.default_rng(seed if seed is not None else (SEED_PB if c.bench == 'prmbench' else SEED_EXT))
    W = np.vstack([np.ones(len(u)), rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=DRAWS)])
    return W, inv, len(u)               # row 0 = point estimate; answer weights = W[:, inv]

def official_from_counts(C, bench):   # C = [tp, fp, tn, fn], positive = valid step
    tp, fp, tn, fn = np.moveaxis(np.asarray(C, float), -1, 0)
    f1p = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
    f1n = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(tn), where=(2 * tn + fp + fn) > 0)
    return 50 * (f1p + f1n) if bench == 'prmbench' else .5 * (f1p + f1n)
```

`S8.boot(c, a, b, Wa)` returns the paired difference a − b, in within-AUC and in PRMScore, as a point estimate plus the 2.5%/97.5% quantiles over the 2,000 draws.
