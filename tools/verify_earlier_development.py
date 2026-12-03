#!/usr/bin/env python3
"""Recount the earlier development outcomes directly from the saved pair lists."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np


def document(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as stream:
        return json.load(stream)


def score(rows,predictions):
    groups=defaultdict(list)
    total_correct=total_called=total_reference=empty_correct=0
    molecules={}
    for row in rows:
        name=row['name']
        seq=row['seq']
        truth=set(map(tuple,row['pairs']))
        calls=set(map(tuple,predictions[name]))
        if row['observed']!=list(range(len(seq))) or len(calls)!=len(predictions[name]):
            raise ValueError('incomplete reference or duplicate predictions at '+name)
        if any(not 0<=i<j<len(seq) for i,j in calls|truth):
            raise ValueError('pair outside sequence at '+name)
        correct=len(truth&calls)
        f1=2*correct/(len(truth)+len(calls)) if truth or calls else 1.
        groups[row['group']].append(f1)
        molecules[name]={'tp':correct,'fp':len(calls)-correct,'fn':len(truth)-correct,'f1':f1}
        total_called+=len(calls)
        total_reference+=len(truth)
        total_correct+=correct
        empty_correct+=not truth and not calls
    averages={g:mean(v) for g,v in groups.items()}
    return {'n':len(rows),'groups':len(groups),'tp':total_correct,'fp':total_called-total_correct,
            'fn':total_reference-total_correct,'family_group_mean':mean(averages.values()),
            'micro_f1':2*total_correct/max(1,total_called+total_reference),
            'empty_references':sum(not r['pairs'] for r in rows),'empty_correct':empty_correct,
            'group_f1':averages,'per_sequence':molecules}


def matching(value, recorded, field):
    if not np.isclose(value,recorded,rtol=0,atol=1e-12):
        raise ValueError(f'{field} differs: {value} versus {recorded}')


def paired(a,b):
    groups=sorted(a)
    diffs=np.array([a[g]-b[g] for g in groups])
    draws=np.random.default_rng(20261206).integers(len(groups),size=(10000,len(groups)))
    means=np.mean(diffs[draws],axis=1)
    return {'delta_macro':mean(diffs),'ci95':np.percentile(means,[2.5,97.5]).tolist()}


def verify(earlier,run,seed,output):
    with (earlier/'development_reference.jsonl').open() as f:
        rows=list(map(json.loads,f))
    source=document(run/f'seed{seed}'/'earlier_development_gate.json')
    lightweight=document(earlier/'fixed_readout_replication.json')
    calls=document(earlier/'frozen_inputs'/'fixed_family_readout.json.gz')['pairs_by_arm']
    for key in source['methods']:
        path=f'source_s{seed}_{key}.json.gz' if key in ('experimental','teacher','unadapted') else key+'.json.gz'
        calls[key]=document(earlier/'frozen_inputs'/path)['pairs']
    compact={}
    for key,record in (source['methods']|lightweight['methods']).items():
        own=score(rows,calls[key])
        for n,v in own.items():
            if n=='per_sequence':
                for name,metrics in v.items():
                    for metric,value in metrics.items():
                        matching(value,record[n][name][metric],key+' '+name+' '+metric)
            elif n=='group_f1':
                for name,value in v.items():
                    matching(value,record[n][name],key+' '+name)
            else:
                matching(v,record[n],key+' '+n)
        compact[key]={k:v for k,v in own.items() if k not in ('group_f1','per_sequence')}
    verified={}
    for name,candidate,report,controls in [('source','experimental',source,('teacher','unadapted')),
                                           ('low_dimensional','aligned',lightweight,('embedding','shuffled'))]:
        effects={}
        for control,record in report['paired'].items():
            effect=paired(score(rows,calls[candidate])['group_f1'],score(rows,calls[control])['group_f1'])
            matching(effect['delta_macro'],record['delta_macro'],name+' '+control)
            for v,w in zip(effect['ci95'],record['ci95'],strict=True):
                matching(v,w,name+' '+control+' interval')
            effects[control]=effect
        passed=all(effects[c]['delta_macro']>=.02 and effects[c]['ci95'][0]>0 for c in controls)
        if passed!=report['passed']:
            raise ValueError('different gate decision for '+name)
        verified[name]={'passed':passed,'paired':effects}
    strata={}
    empty_calls={r['name']:[] for r in rows}
    empty_baseline=score(rows,empty_calls)
    empty_baseline={k:v for k,v in empty_baseline.items() if k not in ('group_f1','per_sequence')}
    for name,members in [('historical_extractor',[r for r in rows if r['historical_extractor_eligible']]),
                         ('nonempty_reference',[r for r in rows if r['pairs']]),
                         ('empty_reference',[r for r in rows if not r['pairs']])]:
        stats={}
        for k,edges in calls.items():
            result=score(members,edges)
            stats[k]={i:result[i] for i in ('n','groups','family_group_mean','micro_f1','tp','fp','fn','empty_correct')}
        strata[name]=stats
    output.write_text(json.dumps({'sequences':len(rows),'groups':len({r['group'] for r in rows}),
                                  'methods':compact,'contrasts':verified,'descriptive_strata':strata,
                                  'always_empty_descriptive':empty_baseline},
                                 indent=2,allow_nan=False)+'\n')
    print('recomputed every sequence, group, endpoint and registered decision:',len(rows),'RNAs;',len(compact),'methods')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('earlier',type=Path)
    parser.add_argument('adaptation',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    verify(args.earlier,args.adaptation,args.seed,args.output)
