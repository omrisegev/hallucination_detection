import json, sys, numpy as np
from scipy.stats import spearmanr, rankdata
sys.path.insert(0, '/home/user/work/delta')
import deltabench_official as O, ssl_gap as L
exec(open('eval_delta.py').read().split("rng = np.random")[0])   # reuse loading + arms (no eval)
C = np.load(SC + 'SCORES_sa_qwen_prm_deltabench_ext_CHANNELS.npz'); ch = C['channels__N16'].astype(float); cn = list(C['channel_names__N16'])
def within_auc(s, yy, mask=None):
    v = []
    for a, b in zip(off[:-1], off[1:]):
        idx = np.arange(a, b) if mask is None else np.arange(a, b)[mask[a:b]]
        yj = yy[idx]
        if yj.sum() == 0 or yj.sum() == len(yj): continue
        r = rankdata(s[idx]); p = yj.sum(); v.append((r[yj].sum() - p * (p + 1) / 2) / (p * (len(yj) - p)))
    return float(np.mean(v))
def wsp(s): return float(np.nanmean([spearmanr(s[a:b], steplen[a:b])[0] for a, b in zip(off[:-1], off[1:]) if b - a > 3]))
out = {'channels': {c: dict(within_spearman_len=wsp(ch[:, i]), within_auc=within_auc(ch[:, i], y)) for i, c in enumerate(cn)}}
f1 = lambda fl: 100 * float(np.nanmean(O.per_sample(O.sets_from_flags(fl, off), tg)['F1']))
out['ref_length_only_GAP'] = f1(L.gap_flags(steplen, off)); out['ref_length_only_musigma'] = f1(O.musigma_flags(steplen, True))
k = L.gap_counts(L.answer_z(s0, off), off); rr = np.random.default_rng(1)
out['ref_random_same_k_GAP_mean20'] = float(np.mean([f1(L.topk_flags(rr.random(len(s0)), off, k)) for _ in range(20)]))
late = start_tok >= 4096
out['length_only_auc_ext_before_after_4096'] = [within_auc(steplen, y, ext_step & ~late), within_auc(steplen, y, ext_step & late)]
out['median_steplen_ext_before_after'] = [float(np.median(steplen[ext_step & ~late])), float(np.median(steplen[ext_step & late]))]
json.dump(out, open('EXTRA_DIAG.json', 'w'), indent=1); print(json.dumps(out, indent=1))
