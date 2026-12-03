#!/usr/bin/env python3
"""Evaluate the source intervention on the earlier, training-side experimental window."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_family_resnet_energy import paired_result
from family_embedding_motif_probe import read_embeddings
from family_motif_probe import valid_pair_mask, nussinov_map
from fit_experimental_source_heads import STUDY
from prepare_experimental_source_trial import BASE, RUN
from rnajepa.encoder import BASE_TO_INDEX, UNK_INDEX
from score_temporal_frozen import summarize
from train_family_resnet_energy import ROOT, TRIAL, EnergyHead


EARLIER = BASE/'experimental_development_20240702_20250701'


@torch.inference_mode()
def predict(arm,seed):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_UNAVAILABLE_ABORT')
    inputs=EARLIER/'sequence_inputs.jsonl'
    with inputs.open() as stream:
        rows=list(map(json.loads,stream))
    if arm=='unadapted':
        home=ROOT/f'resnet_seed{seed}'
        path=home/'no_energy.pt'
        state=torch.load(path,map_location='cpu',weights_only=False)
        convergence=json.loads((home/'convergence.json').read_text())
        if (state['trial'],state['arm'],state['seed'],state['epoch'])!=(TRIAL,'no_energy',seed,convergence['best_epoch']['no_energy']):
            raise ValueError('incorrect unadapted checkpoint')
    else:
        home=RUN/f'seed{seed}'
        path=home/(arm+'.pt')
        state=torch.load(path,map_location='cpu',weights_only=False)
        convergence=json.loads((home/'convergence.json').read_text())
        if convergence['status']!='both_arms_converged' or (state['study'],state['seed'],state['arm'],state['epoch'])!=(STUDY,seed,arm,convergence['best_epoch'][arm]):
            raise ValueError('incomplete adaptation or incorrect checkpoint')
    model=EnergyHead().cuda().eval()
    model.load_state_dict(state['state_dict'])
    embedded=read_embeddings(rows,EARLIER/'frozen_inputs'/'sequence_inputs.shard0of1.npz')
    results={}
    for row in rows:
        length,seq=row['length'],row['seq']
        h=torch.as_tensor(embedded[seq],dtype=torch.float32,device='cuda').unsqueeze(0)
        ids=torch.tensor([[BASE_TO_INDEX.get(c,UNK_INDEX) for c in seq]],device='cuda')
        lens=torch.tensor([length],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            matrix=model(h,ids,lens)[0]
        mask=valid_pair_mask(seq)
        values=np.full((length,length),-np.inf,dtype=np.float64)
        i,j=np.nonzero(np.triu(mask,1))
        values[i,j]=matrix.float().cpu().numpy()[i,j]
        results[row['name']]=sorted(nussinov_map(values,mask))
    report={'study':STUDY,'method':arm,'seed':seed,'epoch':state['epoch'],'checkpoint':str(path),
            'device':torch.cuda.get_device_name(0),'input':str(inputs),'n':len(rows),'pairs':results}
    out=EARLIER/'frozen_inputs'/f'source_s{seed}_{arm}.json.gz'
    pending=out.with_suffix('.gz.partial')
    with gzip.open(pending,'wt') as f:
        json.dump(report,f,separators=(',',':'))
    pending.replace(out)
    print(arm,'earlier sequence-only predictions',len(rows),flush=True)


def evaluate(seed):
    home=RUN/f'seed{seed}'
    trained=json.loads((home/'convergence.json').read_text())
    if trained['seed']!=seed or trained['status']!='both_arms_converged':
        raise ValueError('both matched heads must finish before comparison')
    panel=json.loads((EARLIER/'development_label_summary.json').read_text())
    with (EARLIER/'development_reference.jsonl').open() as f:
        rows=list(map(json.loads,f))
    if not rows or len(rows)!=panel['sequences'] or len({r['group'] for r in rows})!=panel['groups']:
        raise ValueError('earlier group or sequence count mismatch')
    methods={}
    for name in ('experimental','teacher','unadapted','contrafold_mea','bpfold_six','mxfold2_trainsetab'):
        filename=f'source_s{seed}_{name}.json.gz' if name in ('experimental','teacher','unadapted') else name+'.json.gz'
        with gzip.open(EARLIER/'frozen_inputs'/filename,'rt') as f:
            predictions=json.load(f)
        if predictions['method']!=name:
            raise ValueError('incorrect reference method')
        methods[name]=summarize(rows,predictions['pairs'],'pairs')
    contrasts={}
    for name in methods:
        if name=='experimental':
            continue
        effect=paired_result(methods['experimental']['group_f1'],methods[name]['group_f1'])
        effect['n_groups']=effect.pop('n_families')
        contrasts[name]=effect
    passed=all(contrasts[k]['delta_macro']>=.02 and contrasts[k]['ci95'][0]>0 for k in ('teacher','unadapted'))
    report={'study':STUDY,'seed':seed,'earlier_window':['2024-07-02','2025-07-01'],
            'sequences':len(rows),'groups':panel['groups'],'methods':methods,'paired':contrasts,'passed':passed}
    (home/'earlier_development_gate.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':passed,'family_group_mean':{k:v['family_group_mean'] for k,v in methods.items()},
                      'paired':contrasts}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('predict','evaluate'))
    parser.add_argument('--arm',choices=('unadapted','experimental','teacher'))
    parser.add_argument('--seed',required=True,type=int)
    options=parser.parse_args()
    if options.phase=='predict':
        if options.arm is None:
            parser.error('predict requires --arm')
        predict(options.arm,options.seed)
    else:
        evaluate(options.seed)
