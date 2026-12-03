#!/usr/bin/env python3
"""Adapt the same supervised head to experimental-source or same-sequence teacher targets."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from family_embedding_motif_probe import read_embeddings
from family_motif_probe import valid_pair_mask
from prepare_experimental_source_trial import RUN
from rnajepa.encoder import BASE_TO_INDEX, UNK_INDEX
from train_family_resnet_energy import (Data, EnergyHead, MIN_DELTA, PATIENCE, ROOT, TRIAL,
                                       cpu_weights, emit, mol_loss, scores)


ARMS = ('experimental','teacher')
STUDY = 'matched_experimental_supervision_v1'


def candidate_labels(edges, mask, i, j):
    observed = np.zeros(mask.shape,dtype=bool)
    for a,b in edges:
        if not 0<=a<b<len(mask):
            raise ValueError('target outside sequence')
        observed[a,b] = True
    target = observed[i,j]
    pos = int(target.sum())
    neg = int(len(target)-pos)
    weights=np.zeros(len(target),np.float32)
    if pos:
        weights[target]=(.5 if neg else 1.)/pos
    if neg:
        weights[~target]=(.5 if pos else 1.)/neg
    return target, weights, len(edges)-pos


class SourceData(Data):
    """Reuse the exact-length batch ordering of the original head."""
    def __init__(self, directory):
        self.rows={}
        for role in ('fit','early_stop'):
            with (directory/(role+'.jsonl')).open() as f:
                self.rows[role]=list(map(json.loads,f))
        all_rows=self.rows['fit']+self.rows['early_stop']
        self.emb=read_embeddings(all_rows)
        self.candidates={}
        self.excluded_pairs={a:0 for a in ARMS}
        for row in all_rows:
            mask=valid_pair_mask(row['seq'])
            i,j=np.nonzero(np.triu(mask,k=1))
            labels={}
            for arm,key in [('experimental','pairs'),('teacher','teacher_pairs')]:
                target,weight,lost=candidate_labels(row[key],mask,i,j)
                labels[arm]=(target,weight)
                self.excluded_pairs[arm]+=lost
            self.candidates[row['name']]=(i.astype(np.int16),j.astype(np.int16),labels)

    def source_batch(self, rows, arms):
        seqs=[r['seq'] for r in rows]
        h=torch.as_tensor(np.stack([self.emb[seq] for seq in seqs]),device='cuda',dtype=torch.float32)
        ids=torch.as_tensor([[BASE_TO_INDEX.get(c,UNK_INDEX) for c in seq] for seq in seqs],device='cuda')
        lengths=torch.as_tensor([len(seq) for seq in seqs],device='cuda')
        candidates=[self.candidates[r['name']] for r in rows]
        batch_indices=np.concatenate([np.full(len(x[0]),k,dtype=np.int32) for k,x in enumerate(candidates)])
        indices=tuple(torch.as_tensor(v,device='cuda',dtype=torch.long) for v in
                      (batch_indices,np.concatenate([x[0] for x in candidates]),np.concatenate([x[1] for x in candidates])))
        batches={}
        for arm in arms:
            truth,weights=(torch.as_tensor(np.concatenate([x[2][arm][n] for x in candidates]),device='cuda',dtype=torch.float32)
                           for n in (0,1))
            batches[arm]=(h,ids,lengths,indices,truth,weights,{})
        return batches


@torch.no_grad()
def held_loss(data, models, active):
    values={arm:defaultdict(list) for arm in active}
    for arm in active:
        models[arm].eval()
    for rows in data.batches(data.rows['early_stop']):
        # Both alternatives are selected against the same experimental validation targets.
        batch=data.source_batch(rows,['experimental'])['experimental']
        sizes=[len(data.candidates[row['name']][0]) for row in rows]
        for arm in active:
            # Candidate indices are contiguous per molecule. Sum each segment without atomic scatter.
            values_per_pair=F.binary_cross_entropy_with_logits(scores(models[arm],batch,'no_energy'),
                                                               batch[4],weight=batch[5],reduction='none')
            losses=[segment.sum(dtype=torch.float64).item() for segment in values_per_pair.split(sizes)]
            for row,loss in zip(rows,losses,strict=True):
                values[arm][row['source_group']].append(loss)
    result={a:float(np.mean([np.mean(v) for v in groups.values()])) for a,groups in values.items()}
    if not all(np.isfinite(x) for x in result.values()):
        raise RuntimeError('nonfinite held-out group loss')
    return result


def train_batch(rows,data,models,opts,active,streams):
    batches=data.source_batch(rows,active)
    producer=torch.cuda.current_stream()
    parallel=len(rows[0]['seq'])<=160 and len(active)>1
    for arm in active:
        stream=streams[arm] if parallel else producer
        stream.wait_stream(producer)
        with torch.cuda.stream(stream):
            opt=opts[arm]
            opt.zero_grad(set_to_none=True)
            loss=mol_loss(models[arm],batches[arm],'no_energy').mean()
            loss.backward()
            nn.utils.clip_grad_norm_(models[arm].parameters(),1.,error_if_nonfinite=True)
            opt.step()
    if parallel:
        for arm in active:
            producer.wait_stream(streams[arm])


def save_checkpoint(path, models, opts, state, seed, epoch):
    temp=path.with_suffix('.pending')
    torch.save({'study':STUDY,'seed':seed,'base_epoch':epoch,'models':{a:m.state_dict() for a,m in models.items()},
                'optimizers':{a:o.state_dict() for a,o in opts.items()},'state':state},temp)
    temp.replace(path)


def fit(directory,seed):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_UNAVAILABLE_ABORT')
    original=ROOT/f'resnet_seed{seed}'
    source=torch.load(original/'no_energy.pt',map_location='cpu',weights_only=False)
    old=json.loads((original/'convergence.json').read_text())
    epoch=old['best_epoch']['no_energy']
    if (source['trial'],source['seed'],source['arm'],source['epoch'])!=(TRIAL,seed,'no_energy',epoch):
        raise ValueError('incorrect initial supervised checkpoint')
    out=directory/f'seed{seed}'
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    data=SourceData(directory)
    init=EnergyHead().cuda()
    init.load_state_dict(source['state_dict'])
    del source
    models={a:deepcopy(init) for a in ARMS}
    del init
    opts={a:torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.001) for a,model in models.items()}
    streams={a:torch.cuda.Stream() for a in ARMS}
    resume=out/'resume.pt'
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=False)
        if (ck['study'],ck['seed'],ck['base_epoch'])!=(STUDY,seed,epoch):
            raise ValueError('resume checkpoint belongs to another trial')
        state=ck['state']
        for arm in ARMS:
            models[arm].load_state_dict(ck['models'][arm])
            opts[arm].load_state_dict(ck['optimizers'][arm])
        del ck
    else:
        # Both are exact copies of the same checkpoint; use the same epoch-zero observation.
        shared=held_loss(data,models,['experimental'])['experimental']
        initial=dict.fromkeys(ARMS,shared)
        state={'epoch':0,'history':[{'epoch':0,'loss':initial}],'best_loss':initial.copy(),'reference':initial.copy(),
               'stale':dict.fromkeys(ARMS,0),'best_epoch':dict.fromkeys(ARMS,0),
               'best':{a:cpu_weights(model) for a,model in models.items()}}
        save_checkpoint(resume,models,opts,state,seed,epoch)
        emit(out/'progress.jsonl',{'stage':'initial','cuda':torch.cuda.get_device_name(0),
             'excluded_target_pairs_outside_model_mask':data.excluded_pairs,'held_loss':initial})
    while any(n<PATIENCE for n in state['stale'].values()):
        current=state['epoch']+1
        active=[a for a in ARMS if state['stale'][a]<PATIENCE]
        torch.manual_seed(20261207+100000*seed+current)
        for arm in active:
            models[arm].train()
        clock=time.monotonic()
        for rows in data.batches(data.rows['fit'],20261207+100000*seed+current):
            train_batch(rows,data,models,opts,active,streams)
        losses=held_loss(data,models,active)
        for arm,loss in losses.items():
            if loss<state['best_loss'][arm]:
                state['best_loss'][arm]=loss
                state['best_epoch'][arm]=current
                state['best'][arm]=cpu_weights(models[arm])
            if loss<state['reference'][arm]-MIN_DELTA:
                state['reference'][arm]=loss
                state['stale'][arm]=0
            else:
                state['stale'][arm]+=1
        event={'epoch':current,'loss':losses,'stale':state['stale'].copy(),'seconds':time.monotonic()-clock}
        state['epoch']=current
        state['history'].append(event)
        save_checkpoint(resume,models,opts,state,seed,epoch)
        emit(out/'progress.jsonl',event)
    for arm in ARMS:
        torch.save({'study':STUDY,'seed':seed,'arm':arm,'base_epoch':epoch,'epoch':state['best_epoch'][arm],
                    'state_dict':state['best'][arm]},out/(arm+'.pt'))
    report={'study':STUDY,'seed':seed,'status':'both_arms_converged','base_checkpoint':str(original/'no_energy.pt'),
            'gpu':torch.cuda.get_device_name(0),'base_epoch':epoch,'best_epoch':state['best_epoch'],
            'best_loss':state['best_loss'],'history':state['history'],'split':str(directory/'split.json'),
            'excluded_target_pairs_outside_model_mask':data.excluded_pairs}
    (out/'convergence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=RUN)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    fit(args.out,args.seed)
