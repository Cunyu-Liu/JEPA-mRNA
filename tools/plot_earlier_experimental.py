#!/usr/bin/env python3
"""Plot two registered comparisons on the earlier complete-coordinate RNA cohort."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(records,out):
    report=json.loads((records/'earlier_pdb'/'independent_scores.json').read_text())
    methods={**report['methods'],'always_empty':report['always_empty_descriptive']}
    source=report['contrasts']['source']['paired']
    frozen=report['contrasts']['low_dimensional']['paired']
    fig,(absolute,effects)=plt.subplots(1,2,figsize=(9.3,3.7),gridspec_kw={'width_ratios':[1,1.05]})
    fig.subplots_adjust(left=.18,right=.965,bottom=.25,top=.81,wspace=.94)
    names=[('BPfold (six models)','bpfold_six'),('MXfold2','mxfold2_trainsetab'),('CONTRAfold','contrafold_mea'),
           ('Unadapted head','unadapted'),('Teacher-label head','teacher'),('PDB-label head','experimental'),
           ('Fixed aligned readout','aligned'),('Always empty','always_empty')]
    for i,(name,key) in enumerate(reversed(names)):
        a=methods[key]
        y=i
        absolute.plot(a['family_group_mean'],y,'o',ms=5.8,color='#12677A',zorder=3)
        absolute.plot(a['micro_f1'],y,'s',ms=5,markerfacecolor='white',markeredgecolor='#874124',zorder=3)
    absolute.set(yticks=range(len(names)),yticklabels=[name for name,_ in reversed(names)],xlim=(-.015,1.0),
                 xlabel='Pair F1',ylim=(-.65,len(names)-.35))
    absolute.set_title('a   Prediction accuracy',loc='left',fontweight='bold',pad=12)
    absolute.plot([],[],'o',ms=5,color='#12677A',label='Group mean')
    absolute.plot([],[],'s',ms=4.5,markerfacecolor='white',markeredgecolor='#874124',label='Pooled pairs')
    absolute.legend(loc='upper center',bbox_to_anchor=(.51,-.28),ncol=2,frameon=False,
                    columnspacing=.9,handletextpad=.25,fontsize=7.5)
    comparisons=[('PDB vs teacher labels',source['teacher']),('PDB labels vs unadapted',source['unadapted']),
                 ('Aligned vs no energy',frozen['embedding']),('Aligned vs shuffled',frozen['shuffled'])]
    effects.axvline(0,color='#415560',lw=.85)
    effects.axvline(.02,color='#798A91',lw=1.15,ls=':')
    for y,(_,r) in enumerate(reversed(comparisons)):
        v=r['delta_macro']; lo,hi=r['ci95']
        effects.errorbar(v,y,xerr=np.array([[v-lo],[hi-v]]),fmt='o' if y>=2 else 'D',
                        color='#12677A' if y>=2 else '#874124',capsize=3,elinewidth=1.5,markersize=5)
    limits=[x for _,r in comparisons for x in r['ci95']]+[0,.02]
    pad=max(.008,.07*(max(limits)-min(limits)))
    effects.set(yticks=range(4),yticklabels=[l for l,_ in reversed(comparisons)],xlabel='Difference in group-mean F1',
                xlim=(min(limits)-pad,max(limits)+pad),ylim=(-.6,3.6))
    effects.set_title('b   Matched comparisons',loc='left',fontweight='bold',pad=12)
    for axis in (absolute,effects):
        axis.grid(axis='x',color='#DEE7E8',lw=.65); axis.set_axisbelow(True)
        axis.tick_params(axis='y',length=0)
        for side in ('top','left','right'):
            axis.spines[side].set_visible(False)
    fig.savefig(out.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.13)
    fig.savefig(out.with_suffix('.png'),dpi=260,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('records',type=Path)
    p.add_argument('output_stem',type=Path)
    a=p.parse_args()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    plot(a.records,a.output_stem)
