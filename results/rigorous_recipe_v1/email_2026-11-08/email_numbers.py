"""Numbers for the 2026-11-08 advisor email (Bracha's LR question + C4.U). CPU, labels only score.

PRMBench, 4 PRMs. Rankings rebuilt here: PRM (answer-z risk), AUTO (stage8.auto), CHAIN (stored CHAIN_N16),
C4.U (frozen recipe). Each is scored under Q80, GAP and the TRUE COUNT (flag the top k_i steps, k_i = labelled
number of erroneous steps in answer i: a labelled reference, not a method). TELE16 standalone and the PRM native
threshold are not rebuildable on this Mac and are taken from stored tables / the Oct 22 email.
Parity gates (exit 1 on any mismatch) against the Oct 22 email, bracha_lr_transfer_v1 and frozen C4.U.

  COLLECTION_DATA=<hd_collection_data> python email_numbers.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'c4u_standalone'))
import c4u_new as N  # noqa: E402

E, S8, K = N.E, N.S8, N.K
PRMS = N.PRMS
META = json.loads((RES / 'prm_boost_collection_v1' / 'tables' / 'STATUS_META.json').read_text())
EXP = json.loads((HERE.parent / 'c4u_standalone' / 'expected_results.json').read_text())['cells']

# ---- Oct 22 email (PRMBench PRMScore). Columns: 2 = TELE16 standalone L-SML, 5 = PRM, 7 = CHAIN (PRM + backbone, L-SML)
EMAIL = {'Q80': {'qwen_prm_7b': (66.01, 67.32, 68.25), 'qwen_prm_72b': (65.63, 69.04, 68.90),
                 'pure_prm': (65.27, 64.72, 67.29), 'rlhflow_prm': (66.10, 56.46, 63.92)},
         'GAP': {'qwen_prm_7b': (68.26, 68.01, 70.40), 'qwen_prm_72b': (67.80, 69.49, 71.09),
                 'pure_prm': (67.63, 66.24, 69.51), 'rlhflow_prm': (68.20, 59.39, 66.25)},
         'native': {'qwen_prm_7b': 65.49, 'qwen_prm_72b': 68.18, 'pure_prm': 65.31, 'rlhflow_prm': 54.43}}

LR = {}
for r in csv.DictReader(open(RES / 'bracha_lr_transfer_v1' / 'RESULTS.csv')):
    LR[(r['benchmark'], r['prm'], r['arm'], r['metric'], r['telemetry'])] = float(r['value'])

A18 = json.loads((RES / 'auto18_spectral_v1' / 'RESULTS.json').read_text()) if (RES / 'auto18_spectral_v1').exists() else \
    json.loads(Path('/Users/osegev/Desktop/hallucination_detection/results/auto18_spectral_v1/RESULTS.json').read_text())
bad = []


def gate(name, got, want, tol):
    ok = abs(got - want) <= tol
    if not ok:
        bad.append(f'{name}: got {got:.4f} want {want:.4f}')
    print(f"  parity {'ok  ' if ok else 'FAIL'} {name}: {got:.4f} vs {want:.4f}")


def q80_flags(s, off):
    z = E.answer_z(s, off)
    return z > np.quantile(z, .8)


def topk(s, off, k):
    f = np.zeros(off[-1], bool)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        kk = int(min(max(k[j], 0), b - a))
        if kk:
            f[a + np.argsort(-s[a:b], kind='stable')[:kk]] = True
    return f


def score(c, ans_eval, flags):
    C = (E.counts_by_answer(c, flags) * ans_eval[:, None]).sum(0)
    return float(E.official_from_counts(C, c.bench))


def wauc(c, ans_eval, s):
    wa = E.per_answer_auc(c.err, s, c.off, None); wa[~ans_eval] = np.nan
    return float(np.nanmean(wa))


out = {'prmbench': {}}
for prm in PRMS:
    print(prm, flush=True)
    c, ans_eval, X, ab, _ = N.load('prmbench', prm, 'R1')
    true_k = np.add.reduceat((c.err.astype(bool) & c.keep).astype(int), c.off[:-1])
    zp = X[:, 0]
    s_auto, _ = S8.auto(E.channels(c, 'N16'), zp)
    r = N.c4u(c, X, ab)
    # AUTO18 (auto18_spectral_v1): L-SML over [answer-z PRM, raw PRM probability, 16 stored answer-z channels]
    s_auto18, _ = S8.fit(np.column_stack([zp, X[:, 1], E.channels(c, 'N16')]), anchor=zp)
    # PRM alone: the stored reference scale of the Oct 22 email (1-reward for Qwen/PURE, logit for RLHFlow);
    # same within-answer order as zp, different spacing, which matters for GAP and Q80.
    prm_arm = 'PRM_Q80_PROB' if META[f'prmbench/{prm}']['prm_reference_scale'] == '1-reward' else 'PRM_Q80'
    ranks = {'PRM': c.arms[prm_arm], 'AUTO': s_auto, 'AUTO18': s_auto18, 'CHAIN': c.arms['CHAIN_N16'], 'C4U': r['rank']}
    cell = {}
    for name, s in ranks.items():
        cell[name] = {'Q80': score(c, ans_eval, q80_flags(s, c.off)),
                      'GAP': score(c, ans_eval, S8.gap_flags(c, s)),
                      'TRUE_COUNT': score(c, ans_eval, topk(s, c.off, true_k)),
                      'within_auc': wauc(c, ans_eval, s)}
    cell['C4U']['own_count'] = score(c, ans_eval, r['flags'])
    cell['C4U']['mean_flags'] = float(r['flags'].sum() / len(true_k))
    cell['mean_true_errors'] = float(true_k.mean())
    cell['PRM']['native'] = EMAIL['native'][prm]; cell['PRM']['score_arm'] = prm_arm
    cell['TELE16'] = {'Q80': EMAIL['Q80'][prm][0], 'GAP': LR[('prmbench', prm, 'TELE_N16', 'PRMScore_GAP', 'standalone')],
                      'within_auc': LR[('prmbench', prm, 'TELE_N16', 'within_auc', 'standalone')],
                      'source': 'Q80: Oct 22 email; GAP and within-AUC: bracha_lr_transfer_v1/RESULTS.csv (standalone)'}
    # ---- parity
    x = EXP[f'prmbench|{prm}|R1']
    gate(f'{prm} C4U own count vs frozen', cell['C4U']['own_count'], x['prmscore'], 1e-9)
    gate(f'{prm} C4U within vs frozen', cell['C4U']['within_auc'], x['within_auc'], 1e-9)
    for rule, i in (('Q80', 1), ('GAP', 1)):
        gate(f'{prm} PRM {rule} vs email', cell['PRM'][rule], EMAIL[rule][prm][i], .006)
        gate(f'{prm} CHAIN {rule} vs email', cell['CHAIN'][rule], EMAIL[rule][prm][2], .006)
    gate(f'{prm} TELE16 GAP stored vs email', cell['TELE16']['GAP'], EMAIL['GAP'][prm][0], .006)
    gate(f'{prm} AUTO GAP vs LR table', cell['AUTO']['GAP'], LR[('prmbench', prm, 'AUTO_N16', 'PRMScore_GAP', 'backbone')], 1e-6)
    gate(f'{prm} AUTO within vs LR table', cell['AUTO']['within_auc'], LR[('prmbench', prm, 'AUTO_N16', 'within_auc', 'backbone')], 1e-6)
    gate(f'{prm} CHAIN within vs LR table', cell['CHAIN']['within_auc'], LR[('prmbench', prm, 'CHAIN_N16', 'within_auc', 'backbone')], 1e-6)
    gate(f'{prm} PRM within vs LR table', cell['PRM']['within_auc'], LR[('prmbench', prm, 'PRM', 'within_auc', 'backbone')], 1e-6)
    a18 = A18[f'prmbench|{prm}']['AUTO18+GAP']
    gate(f'{prm} AUTO18 GAP vs auto18_spectral_v1', cell['AUTO18']['GAP'], a18['gap_prmscore'], 1e-9)
    gate(f'{prm} AUTO18 within vs auto18_spectral_v1', cell['AUTO18']['within_auc'], a18['within_auc'], 1e-9)
    out['prmbench'][prm] = cell

# ---- section 1: LR on PRM800K vs label-free arms (stored, bracha_lr_transfer_v1)
main = {'prmbench': 'PRMScore_GAP', 'socratic': 'macro_f1_GAP'}
sec1 = {}
for b in ('prmbench', 'socratic'):
    sec1[b] = {}
    for prm in PRMS:
        g = lambda arm, m, t='backbone': LR[(b, prm, arm, m, t)]
        sec1[b][prm] = {a: {'prmscore': g(arm, main[b], t), 'within_auc': g(arm, 'within_auc', t)}
                        for a, arm, t in (('PRM (GAP)', 'PRM', 'backbone'), ('TELE16', 'TELE_N16', 'standalone'),
                                          ('AUTO', 'AUTO_N16', 'backbone'), ('LR (PRM800K)', 'LR_a_clean', 'backbone'))}

# ---- section 1b: in-domain labels (supervised_budget_v1, mean over 20 repetitions on the same test halves)
B = list(csv.DictReader(open(RES / 'supervised_budget_v1' / 'BUDGET.csv')))
sec1b = {}
for prm in PRMS:
    rows = lambda k: [r for r in B if r['bench'] == 'prmbench' and r['prm'] == prm and r['k'] == k]
    m = lambda k, col: float(np.mean([float(r[col]) for r in rows(k)]))
    sec1b[prm] = {'AUTO': {'prmscore': m('all', 'AUTO_N16_gap_prmscore'), 'within_auc': m('all', 'AUTO_N16_within_auc')},
                  'LR, 50 labelled answers': {'prmscore': m('50', 'LR17_gap_prmscore'), 'within_auc': m('50', 'LR17_within_auc')},
                  'LR, all labelled answers': {'prmscore': m('all', 'LR17_gap_prmscore'), 'within_auc': m('all', 'LR17_within_auc')},
                  'n_reps': len(rows('all'))}
    assert all(abs(float(r['AUTO_N16_gap_prmscore']) - float(rows('50')[i]['AUTO_N16_gap_prmscore'])) < 1e-9
               for i, r in enumerate(rows('all'))), 'AUTO should not depend on the label budget'

json.dump({'section2_prmbench': out['prmbench'], 'section1_lr_prm800k': sec1, 'section1b_in_domain': sec1b},
          open(HERE / 'NUMBERS.json', 'w'), indent=1)
print('ALL PARITY OK' if not bad else 'PARITY FAIL:\n' + '\n'.join(bad))
sys.exit(1 if bad else 0)
