"""python plot.py -> 01_c4_vs_R1.png (frozen C4 minus R1, selection cells vs new cells)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
ORDER = ['qwen_prm_7b', 'rlhflow_prm', 'qwen_prm_72b', 'pure_prm']
LBL = {'qwen_prm_7b': 'Qwen-7B\n(selection)', 'rlhflow_prm': 'RLHFlow\n(selection)', 'qwen_prm_72b': 'Qwen-72B\n(new)', 'pure_prm': 'PURE\n(new)'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6'})
fig, ax = plt.subplots(figsize=(7.5, 4))
for i, p in enumerate(ORDER):
    m = R[p]['C4_eqwithin']['minus_R1']; v, (lo, hi) = m['delta'], m['ci']
    col = '#9aa7b4' if 'selection' in LBL[p] else '#2a7ab9'
    ax.bar(i, v, .6, color=col, zorder=3); ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt='none', ecolor='#333', capsize=3, zorder=4)
    ax.text(i, hi + .04, f'{v:+.2f}', ha='center', fontsize=9)
ax.axhline(0, color='#333', lw=.8); ax.set_xticks(range(4), [LBL[p] for p in ORDER])
ax.set_ylabel('PRMScore, C4 minus R1 (points)')
ax.set_title('Frozen C4 (one estimator for fusion and count) vs R1, PRMBench, 95% paired CI', fontsize=10)
fig.tight_layout(); fig.savefig(HERE / '01_c4_vs_R1.png', dpi=150); print('ok')
