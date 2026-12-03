"""Plot original dev feature onset AUC against frozen signed L-SML coefficients."""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/auc_weight_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import pearsonr, spearmanr

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
CSV = ROOT / 'features/feature_metrics.csv'
rows = list(csv.DictReader(CSV.open()))
report = {'scope': 'Original frozen development recipe; no fitting or direction changes',
          'auc_definition': 'Mean per-answer AUC: first erroneous step vs preceding correct steps; eligible answers only',
          'weight_definition': 'Signed effective coefficient on the normalized feature column',
          'sources': {}, 'benchmarks': {}}

def record(path):
    report['sources'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

record(CSV)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})
for bench, domain, title in [('processbench', 'ALL', 'ProcessBench'),
                              ('prmbench', 'prmbench', 'PRMBench')]:
    path = ROOT / 'replay' / f'{bench}_dev.npz'
    record(path)
    z = np.load(path, allow_pickle=False)
    names = z['names'].astype(str).tolist()
    selected = [r for r in rows if r['bench'] == bench and r['domain'] == domain
                and r['representation'] == 'raw' and r['statistic'] == 'onset_auc']
    assert len(selected) == len(names) == 16
    by_name = {r['feature']: r for r in selected}
    auc = np.array([float(by_name[n]['mean']) for n in names])
    n = {int(r['n']) for r in selected}
    assert len(n) == 1 and np.isfinite(auc).all()
    n = n.pop()
    for representation in ['head1_input', 'head2_input']:
        rr = {r['feature']: float(r['mean']) for r in rows if r['bench'] == bench
              and r['domain'] == domain and r['representation'] == representation
              and r['statistic'] == 'onset_auc'}
        assert np.allclose(auc, [rr[k] for k in names], atol=1e-12)
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.3))
    fig.subplots_adjust(left=.07, right=.98, top=.82, bottom=.34, wspace=.18)
    fig.suptitle(f'{title}: feature AUC vs L-SML weight', fontsize=21, weight='bold', y=.97)
    fig.text(.5, .91, f'Original dev recipe | 16 features | AUC averaged over {n:,} eligible answers',
             ha='center', color='#475569', fontsize=12)
    result = {'eligible_auc_answers': n, 'heads': {}, 'features': []}
    for head, ax in enumerate(axes, 1):
        w = z[f'weights{head}']
        assert w.shape == auc.shape and np.isfinite(w).all()
        r = float(pearsonr(auc, w).statistic)
        rho = float(spearmanr(auc, w).statistic)
        slope, intercept = np.polyfit(auc, w, 1)
        result['heads'][str(head)] = {'pearson_r': r, 'spearman_rho': rho,
                                     'ols_slope': float(slope)}
        ax.axvline(.5, color='#94a3b8', linestyle=':', linewidth=1.3)
        xx = np.array([.32, .88])
        ax.plot(xx, slope*xx+intercept, color='#94a3b8', linestyle='--', linewidth=1, zorder=1)
        colors = ['#dc4e40' if a < .5 else '#2563a0' for a in auc]
        ax.scatter(auc, w, c=colors, s=190, edgecolors='white', linewidth=1, zorder=3)
        # Labels remain readable even for nearly coincident observations.
        offsets = {}
        occupied = []
        for i, (a, weight) in enumerate(zip(auc, w)):
            x, y = a, weight
            # Move numeric label only when another marker is extremely close.
            close = [j for j, (aa, ww) in enumerate(zip(auc[:i], w[:i]))
                     if abs(a-aa) < .022 and abs(weight-ww) < .018]
            if close:
                dy = 17 if len(close) % 2 else -18
                ax.annotate(str(i+1), (a, weight), xytext=(15, dy), textcoords='offset points',
                            ha='center', va='center', color='#172b40', fontsize=9, weight='bold',
                            bbox=dict(boxstyle='circle,pad=.2', fc='white', ec=colors[i], lw=.8),
                            arrowprops=dict(arrowstyle='-', color=colors[i], lw=.7), zorder=5)
            else:
                ax.text(x, y, str(i+1), color='white', ha='center', va='center',
                        fontsize=8, weight='bold', zorder=4)
        ax.set(xlim=(.32,.89), ylim=(0,.425), xlabel='Feature AUC (first error vs preceding steps)',
               title=f'Head {head}: ' + ('within-answer normalization' if head == 1 else 'dataset normalization'))
        ax.set_ylabel('Signed L-SML coefficient' if head == 1 else '')
        ax.grid(alpha=.15)
        ax.text(.04,.96,f'Pearson r = {r:.2f}\nSpearman ρ = {rho:.2f}', transform=ax.transAxes,
                va='top', fontsize=11, bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    for i, name in enumerate(names):
        result['features'].append({'feature': name, 'auc': float(auc[i]),
                                   'head1_weight': float(z['weights1'][i]),
                                   'head2_weight': float(z['weights2'][i])})
    for i, name in enumerate(names):
        col, row = divmod(i, 4)
        fig.text(.075+col*.235, .265-row*.037, f'{i+1:2d}  {name}', fontsize=10,
                 color='#dc4e40' if auc[i] < .5 else '#172b40')
    fig.text(.075,.075,'Red: AUC below 0.5. Dashed: descriptive linear trend; dotted: chance AUC.',
             fontsize=10,color='#475569')
    fig.text(.075,.047,'Weights are learned without labels from covariance; AUC uses dev labels only for this diagnostic.',
             fontsize=10,color='#475569')
    fig.savefig(OUT / f'{bench}_auc_weight.png', dpi=190)
    fig.savefig(OUT / f'{bench}_auc_weight.svg')
    plt.close(fig)
    report['benchmarks'][bench] = result
(OUT/'RESULT.json').write_text(json.dumps(report, indent=2)+'\n')
with (OUT/'POINTS.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=['benchmark','feature','auc','head1_weight','head2_weight'])
    writer.writeheader()
    for b, data in report['benchmarks'].items():
        writer.writerows({'benchmark': b, **r} for r in data['features'])
print(json.dumps({b:d['heads'] for b,d in report['benchmarks'].items()},indent=2))
