#!/usr/bin/env python3
"""Apply the unchanged family probe to an earlier experimental-structure development cohort."""
import argparse
import gzip
import json

import numpy as np
import torch

from evaluate_experimental_source_trial import EARLIER
from evaluate_family_resnet_energy import paired_result
from family_embedding_motif_probe import load_rows, read_embeddings
from family_motif_probe import BPfoldEnergyTable, TABLE, cuda, nussinov_map, position_features, valid_pair_mask
from prepare_experimental_source_trial import BASE, RUN
from score_temporal_frozen import summarize


PRIOR = BASE/'family_motif_probe_20261204'
ARMS = ('embedding','aligned','shuffled')


@torch.inference_mode()
def predict():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_UNAVAILABLE_ABORT')
    with gzip.open(PRIOR/'embedding.json.gz','rt') as f:
        fitted=json.load(f)
    with np.load(PRIOR/'family_embedding_projection.npz') as saved:
        mean=cuda(saved['train_mean'])
        transform=cuda(saved['train_transform'])
    weights={arm:cuda(fitted['fit'][arm]['coefs']) for arm in ARMS}
    table=BPfoldEnergyTable(TABLE)

    def apply(sequence, row_index, embedding):
        projected=((cuda(embedding)-mean)@transform).float().cpu().numpy()
        x=position_features(sequence,row_index,table)
        left,right=projected[x['i']],projected[x['j']]
        base=np.concatenate((left*right,np.abs(left-right)),axis=1)
        group=cuda(x['group'],torch.long)
        mask=valid_pair_mask(sequence)
        structures={}
        for arm in ARMS:
            features=base if arm=='embedding' else np.concatenate((base,x[arm]),axis=1)
            score=weights[arm][group]+cuda(features)@weights[arm][36:]
            matrix=np.full(mask.shape,-np.inf)
            matrix[x['i'],x['j']]=score.cpu().numpy()
            structures[arm]=sorted(nussinov_map(matrix,mask))
        return structures

    historical=sorted(load_rows(fitted['splits'])['dev'],key=lambda r:(r['length'],r['sequence_id']))
    checks=[historical[i] for i in (0,len(historical)//2,len(historical)-1)]
    features=read_embeddings(checks)
    for row in checks:
        actual=apply(row['seq'],row['source_row_index'],features[row['seq']])
        for arm in ARMS:
            ref=fitted['dev'][arm]['per_family'][row['family_id']]['pred_pairs']
            if actual[arm]!=sorted(map(tuple,ref)):
                raise ValueError('frozen readout failed original molecule parity')
    with (EARLIER/'sequence_inputs.jsonl').open() as f:
        rows=list(map(json.loads,f))
    embedded=read_embeddings(rows,EARLIER/'frozen_inputs'/'sequence_inputs.shard0of1.npz')
    results={arm:{} for arm in ARMS}
    for row in rows:
        idx=1_000_000+int(row['name'].split('_')[1])
        structures=apply(row['seq'],idx,embedded[row['seq']])
        for arm in ARMS:
            results[arm][row['name']]=structures[arm]
    output={'params':str(PRIOR/'embedding.json.gz'),'projection':str(PRIOR/'family_embedding_projection.npz'),
            'original_prediction_parity':{r['sequence_id']:r['length'] for r in checks},
            'device':torch.cuda.get_device_name(0),'n':len(rows),'pairs_by_arm':results}
    out=EARLIER/'frozen_inputs'/'fixed_family_readout.json.gz'
    pending=out.with_suffix('.gz.partial')
    with gzip.open(pending,'wt') as f:
        json.dump(output,f,separators=(',',':'))
    pending.replace(out)
    print('frozen readout predictions',len(rows),'replayed original structures',len(checks)*len(ARMS),flush=True)


def evaluate():
    fit=json.loads((RUN/'seed0'/'convergence.json').read_text())
    if fit['status']!='both_arms_converged':
        raise ValueError('wait for source-adaptation parameters to be frozen')
    with (EARLIER/'development_reference.jsonl').open() as f:
        rows=list(map(json.loads,f))
    with gzip.open(EARLIER/'frozen_inputs'/'fixed_family_readout.json.gz','rt') as f:
        fixed=json.load(f)
    methods={a:summarize(rows,fixed['pairs_by_arm'][a],'pairs') for a in ARMS}
    effects={}
    for control in ('embedding','shuffled'):
        effect=paired_result(methods['aligned']['group_f1'],methods[control]['group_f1'])
        effect['n_groups']=effect.pop('n_families')
        effects[control]=effect
    passed=all(v['delta_macro']>=.02 and v['ci95'][0]>0 for v in effects.values())
    report={'scope':'earlier development window, fixed 16-PC readout replication','methods':methods,'paired':effects,'passed':passed}
    (EARLIER/'fixed_readout_replication.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':passed,'paired':effects,'group_means':{k:v['family_group_mean'] for k,v in methods.items()}}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('predict','evaluate'))
    if p.parse_args().phase=='predict':
        predict()
    else:
        evaluate()
