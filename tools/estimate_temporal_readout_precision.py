#!/usr/bin/env python3
"""Plan the registered two-contrast decision using dispersion in earlier PDB groups only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


N_GROUPS=33
N_TRIALS=5000
N_BOOTSTRAPS=10000
EFFECTS=(0.,.02,.08)
CONTROLS=('embedding','shuffled')


def differences(rows,methods):
    by_group=defaultdict(list)
    scores={arm:v['per_sequence'] for arm,v in methods.items()}
    for row in rows:
        name=row['name']
        by_group[row['group']].append([scores['aligned'][name]['f1']-scores[c][name]['f1'] for c in CONTROLS])
    return np.array([np.mean(by_group[g],axis=0) for g in sorted(by_group)])


def simulate(observed,bootstrap_weights):
    residual=observed-observed.mean(0)
    if min(EFFECTS)+residual.min() < -1 or max(EFFECTS)+residual.max() > 1:
        raise ValueError('a shifted group contrast would be outside the possible pair-F1 interval')
    rng=np.random.default_rng(20261208)
    indices=rng.integers(len(residual),size=(N_TRIALS,N_GROUPS))
    passes=np.zeros(len(EFFECTS),int)
    widths=[]
    for start in range(0,N_TRIALS,40):
        cohort=residual[indices[start:start+40]]
        estimates=cohort.mean(1)
        columns=cohort.transpose(1,0,2).reshape(N_GROUPS,-1)
        resampled=np.einsum('ij,jk->ik',bootstrap_weights,columns,optimize=False)
        bounds=np.quantile(resampled,[.025,.975],axis=0).reshape(2,len(cohort),2)
        widths.extend(bounds[1]-bounds[0])
        for i,effect in enumerate(EFFECTS):
            passes[i]+=np.sum(np.all(estimates+effect>=.02,axis=1)&np.all(bounds[0]+effect>0,axis=1))
    scenarios=[]
    for effect,count in zip(EFFECTS,passes):
        rate=float(count)/N_TRIALS
        scenarios.append({'common_true_effect':effect,'passed':int(count),'fraction':rate,
                          'monte_carlo_se':float(np.sqrt(rate*(1-rate)/N_TRIALS))})
    return {'source_groups':len(observed),'source_mean':observed.mean(0).tolist(),
            'source_sd':observed.std(0,ddof=1).tolist(),'contrast_correlation':float(np.corrcoef(observed.T)[0,1]),
            'median_interval_width':np.median(widths,axis=0).tolist(),'scenarios':scenarios}


def run(earlier):
    with (earlier/'development_reference.jsonl').open() as f:
        rows=list(map(json.loads,f))
    methods=json.loads((earlier/'fixed_readout_replication.json').read_text())['methods']
    # The registered percentile interval resets this seed for each paired contrast.
    bootstrap=np.random.default_rng(20261206).integers(N_GROUPS,size=(N_BOOTSTRAPS,N_GROUPS))
    multiplicities=np.zeros((N_BOOTSTRAPS,N_GROUPS))
    np.add.at(multiplicities,(np.arange(N_BOOTSTRAPS)[:,None],bootstrap),1.)
    weights=multiplicities/N_GROUPS
    estimates={}
    for name,subset in [('all_earlier',rows),('historical_extractor',[r for r in rows if r['historical_extractor_eligible']])]:
        estimates[name]={'source_sequences':len(subset),**simulate(differences(subset,methods),weights)}
    report={'scope':'conditional design scenarios based only on earlier group-level errors; no later evaluation',
            'assumption':'independent group draws from the centered empirical joint distribution; both true contrasts set to the same specified value',
            'hypothetical_groups':N_GROUPS,'simulated_trials':N_TRIALS,'bootstrap_draws_per_trial':N_BOOTSTRAPS,
            'controls':list(CONTROLS),'selection':'both means at least +0.02 and both paired percentile lower bounds above zero',
            'dispersion_sources':estimates}
    (earlier/'readout_design_precision.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(estimates),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('earlier',type=Path)
    run(p.parse_args().earlier.resolve())
