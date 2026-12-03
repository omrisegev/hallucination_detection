"""Standalone figure for the two authorized direction diagnostics."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/prm-direction-flip-mpl')
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
r=json.loads((HERE/'RESULT.json').read_text())
names=['baseline','flip_fixed_weights','flip_refit_lsml']
labels=['Current method','Flip; keep weights fixed','Flip; refit both L-SML heads']
colors=['#64748b','#c2560c','#367c85']
fig,axs=plt.subplots(1,2,figsize=(12.5,4.9),dpi=180,sharey=True)
fig.subplots_adjust(left=.28,right=.97,top=.73,bottom=.28,wspace=.31)
fig.text(.035,.94,'Direction flips: fixed weights versus L-SML refit',fontsize=16,weight='bold')
fig.text(.035,.86,'energy_innovation and top50_js; development data only; original GAP and thresholds unchanged',fontsize=10.5)
for ax,bench,key,title in zip(axs,['processbench','prmbench'],['F1','PRMScore'],['ProcessBench: official F1','PRMBench: PRMScore']):
    m=r['results'][bench]['methods'];base=m['baseline'][key]
    ax.axvline(base,color='#666',ls='--',lw=1,alpha=.6)
    for y,(name,color) in enumerate(zip(names,colors)):
        v=m[name][key];lo,hi=m[name][key+'_ci95']
        ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=color,markersize=7,capsize=4,lw=1.6)
        ax.annotate(f'{v:.2f}',(v,y),xytext=(0,12),textcoords='offset points',ha='center',color=color,fontsize=10,weight='bold')
    delta=m['flip_fixed_weights']['delta_vs_baseline'];lo,hi=delta['ci95']
    ax.set_yticks(range(3),labels);ax.set_ylim(2.6,-.6)
    ax.set_title(title+f"\nPaired fixed-weight delta: {delta['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}]",fontsize=10.5)
    ax.set_xlabel('Score (higher is better; axis truncated)');ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.text(.035,.035,'N = 1,695 ProcessBench development answers; 3,499 PRMBench development rows (3,119 scored; controls excluded).\nError bars: 95% question-group bootstrap intervals, conditional on fitted maps. Refitting exactly restores baseline scores and flags.\nStep-feature polarity flips after the frozen token readout; not token-stream flips before top-10 selection. Source: RESULT.json.',fontsize=9,color='#555',linespacing=1.5)
fig.savefig(HERE/'direction_flip_dev.png',facecolor='white')
print(HERE/'direction_flip_dev.png')
