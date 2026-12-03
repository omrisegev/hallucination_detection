"""Export scientific method and nuisance comparisons for this frozen run."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/lsml_length_matplotlib')
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
R=json.loads((HERE/'RESULT.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
methods=['top10_lsml','selected_lsml','top10_equal','selected_equal']
labels=['Top10\nL-SML','New readouts\nL-SML','Top10\nMean','New readouts\nMean']
colors=['#64748b','#2563a0','#94a3b8','#319885']
fig,axes=plt.subplots(2,2,figsize=(13,10))
for row,(bench,title) in enumerate([('processbench','ProcessBench'),('prmbench','PRMBench')]):
    for col,(scope,subtitle) in enumerate([('evaluation_groups','Primary: held-out calibration groups'),('full_dev','Secondary: full development set')]):
        p=R['benchmarks'][bench]['panels'][scope];metric=p['metric'];ax=axes[row,col]
        numbers=[]
        for i,(m,color) in enumerate(zip(methods,colors)):
            d=p['methods'][m];y=d[metric];lo,hi=d[metric+'_ci95'];numbers += [lo,hi,y]
            ax.vlines(i,lo,hi,colors=color,lw=2);ax.scatter(i,y,c=color,s=55,zorder=3)
            ax.text(i+.09,y,f'{y:.2f}',fontsize=10,va='center',weight='bold')
        frozen=p['methods']['frozen_current'][metric];numbers.append(frozen)
        ax.axhline(frozen,c='#a54743',ls='--',lw=1.2)
        ax.set_xticks(range(4),labels);ax.set_xlim(-.5,3.8)
        ax.set_ylim(min(numbers)-2,max(numbers)+2)
        ax.grid(axis='y',alpha=.15);ax.set_ylabel(metric)
        n=p['methods']['selected_lsml']['n_scored_answers']
        ax.set_title(f'{title}: {subtitle}\n{n:,} scored answers',fontsize=11,weight='bold')
fig.suptitle('Synthetic readout calibration: matched arms and frozen reference',fontsize=16,weight='bold')
fig.legend(handles=[Line2D([0],[0],c='#a54743',ls='--',label='Context: frozen current method (original all-pair threshold)'),
                    Line2D([0],[0],c='#2563a0',marker='o',label='Points and 95% question-group bootstrap intervals')],
           loc='lower center',ncol=1,frameon=False,bbox_to_anchor=(.5,.005))
fig.tight_layout(rect=[0,.09,1,.95]);fig.savefig(HERE/'performance.png',dpi=190);fig.savefig(HERE/'performance.svg');plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12,5.4))
for ax,(bench,title) in zip(axes,[('processbench','ProcessBench'),('prmbench','PRMBench')]):
    d=R['benchmarks'][bench]['nuisance'];folds=['fit','validation','calibration','evaluation'];x=np.arange(4)
    before=[d[f]['mean_baseline'] for f in folds];after=[d[f]['mean_selected'] for f in folds]
    ax.bar(x-.17,before,width=.34,color='#94a3b8',label='Original top10')
    ax.bar(x+.17,after,width=.34,color='#2563a0',label='Selected readouts')
    for i,(a,b) in enumerate(zip(before,after)):
        ax.text(i-.17,a+.006,f'{a:.3f}',ha='center',fontsize=9)
        ax.text(i+.17,b+.006,f'{b:.3f}',ha='center',fontsize=9)
    ax.set_xticks(x,['Fit','Validation','Calibration','Evaluation']);ax.set_ylim(0,.31)
    ax.set_title(title,fontsize=14,weight='bold');ax.set_ylabel('Mean nuisance R² across 11 channels and 2 heads')
    ax.grid(axis='y',alpha=.15)
fig.suptitle('Length/position association fell, including on reserved evaluation groups',fontsize=14,weight='bold')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(HERE/'nuisance.png',dpi=190);plt.close(fig)
print('Wrote performance and nuisance figures')
