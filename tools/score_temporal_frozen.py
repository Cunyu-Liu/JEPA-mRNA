#!/usr/bin/env python3
"""Joint unblinding of the predeclared RNA PDB panels after both internal gates pass."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from evaluate_family_resnet_energy import paired_result
from train_family_resnet_energy import ROOT, ARMS
from xens2_ensemble_sweep import FOLDNAR, BASELINE, locked_selection


def summarize(rows,predictions,reference_key):
    families=defaultdict(list);totals=np.zeros(3,np.int64);empty_truth=0;empty_correct=0;by_id={}
    for r in rows:
        observed=set(r['observed'])
        truth={tuple(p) for p in r[reference_key]}
        raw=predictions[r['name']]
        if any(not 0<=i<j<r['length'] for i,j in raw) or len(set(map(tuple,raw)))!=len(raw):
            raise ValueError('invalid predicted pairs in '+r['name'])
        predicted={(i,j) for i,j in raw if i in observed and j in observed}
        tp,fp,fn=len(predicted&truth),len(predicted-truth),len(truth-predicted)
        f1=2*tp/(2*tp+fp+fn) if predicted or truth else 1.
        empty_truth+=not truth;empty_correct+=not truth and not predicted
        totals+=tp,fp,fn; families[r['group']].append(f1)
        by_id[r['name']]={"tp":tp,"fp":fp,"fn":fn,"f1":f1,"masked_prediction_count":len(raw)-len(predicted)}
    group_f1={g:float(np.mean(v)) for g,v in families.items()};tp,fp,fn=map(int,totals)
    return {"n":len(rows),"groups":len(families),"tp":tp,"fp":fp,"fn":fn,"family_group_mean":float(np.mean(list(group_f1.values()))),
            "micro_f1":2*tp/max(1,2*tp+fp+fn),"micro_precision":tp/max(1,tp+fp),"micro_recall":tp/max(1,tp+fn),
            "empty_references":empty_truth,"empty_correct":empty_correct,"group_f1":group_f1,"per_sequence":by_id}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--panel',type=Path,required=True)
    args=ap.parse_args()
    for seed in (0,1):
        gate=json.loads((ROOT/f'resnet_seed{seed}'/'development_gate.json').read_text())
        if not gate['passed'] or gate['seed']!=seed:raise ValueError('external unblinding requires both internal gates')
    selected=locked_selection(json.loads((FOLDNAR/'official_label_training_v1/ensemble_sweep.json').read_text()))
    baselines=list(dict.fromkeys([BASELINE,selected,'bpfold_six','contrafold_mea','eternafold_mea','rnafold_mfe']))
    original_baselines = list(baselines)
    extra_name = 'mxfold2_trainsetab'
    extra_path = args.panel / 'frozen_predictions' / (extra_name + '.json.gz')
    if extra_path.is_file():
        baselines.append(extra_name)
    methods=[f'resnet_s{s}_{k}' for s in (0,1) for k in ARMS]+baselines
    lock=json.loads((args.panel/'panel_lock.json').read_text());preds={}
    external_input=Path(lock['panels']['sensitivity']['inputs'])
    with external_input.open() as f:ids={r['name'] for r in map(json.loads,f)}
    for system in methods:
        with gzip.open(args.panel/'frozen_predictions'/(system+'.json.gz'),'rt') as f:record=json.load(f)
        if record['method']!=system or set(record['pairs'])!=ids or Path(record['inputs'])!=external_input:
            raise ValueError('prediction identity or locked coverage mismatch: '+system)
        preds[system]=record['pairs']
    report={'status':'joint_external_evaluation','panels':{},'primary_seed':0,'registered_baselines':original_baselines,
            'additional_prespecified_baselines':{extra_name:'full_coverage' if extra_path.is_file() else 'incomplete_see_native_log'}}
    for name,spec in lock['panels'].items():
        with Path(spec['reference']).open() as f:rows=list(map(json.loads,f))
        report['panels'][name]={}
        for ref in ('pairs','raw_chemical_pairs'):
            scores={key:summarize(rows,values,ref) for key,values in preds.items()}
            paired={}
            for seed in (0,1):
                candidate=f'resnet_s{seed}_aligned';controls=[f'resnet_s{seed}_no_energy',f'resnet_s{seed}_shuffled']
                comparisons={key:paired_result(scores[candidate]['group_f1'],scores[key]['group_f1']) for key in controls+baselines}
                for c in comparisons.values():c['n_groups']=c.pop('n_families')
                paired[candidate]={'vs':comparisons,'passed_matched':all(comparisons[k]['delta_macro']>=.02 and comparisons[k]['ci95'][0]>0 for k in controls)}
            report['panels'][name][ref]={'methods':scores,'paired':paired}
    tmp=args.panel/'external_results.json.gz.tmp'
    with gzip.open(tmp,'wt') as f:json.dump(report,f,separators=(',',':'),allow_nan=False)
    tmp.replace(args.panel/'external_results.json.gz')
    print(json.dumps({'primary':report['panels']['primary']['pairs']['paired']['resnet_s0_aligned']}),flush=True)


if __name__=='__main__':main()
