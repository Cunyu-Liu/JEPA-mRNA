#!/usr/bin/env python3
"""Stage family- and cluster-disjoint fit, early-stop and model-development data."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from family_motif_probe import DATA, META


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    out=ap.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    with gzip.open(META,'rt') as f:
        registry=[r for r in map(json.loads,f) if r['family_assignment'] in ('train','dev')]
    with DATA.open() as f:
        source=list(map(json.loads,f))
    train=[r for r in registry if r['family_assignment']=='train']
    dev=[r for r in registry if r['family_assignment']=='dev']
    families={r['family_id'] for r in train}
    parent={k:k for k in families}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    seen={}
    for r in train:
        k=r['family_id']
        if r['cluster_id'] in seen:
            parent[root(k)]=root(seen[r['cluster_id']])
        else:
            seen[r['cluster_id']]=k
    groups=defaultdict(set)
    for k in sorted(families):
        groups[root(k)].add(k)
    rng=np.random.default_rng(20261206)
    order=rng.permutation(sorted(groups)).tolist()
    sizes=np.cumsum([len(groups[g]) for g in order])
    n=int(np.argmin(np.abs(sizes-.1*len(families))))+1
    stop=set().union(*(groups[g] for g in order[:n]))
    cohorts={'fit':[r for r in train if r['family_id'] not in stop],
             'early_stop':[r for r in train if r['family_id'] in stop],'development':dev}
    from itertools import combinations
    for a,b in combinations(cohorts.values(),2):
        for field in ('family_id','cluster_id','sequence_id'):
            if {r[field] for r in a} & {r[field] for r in b}:
                raise ValueError('overlap in '+field)
    report={'protocol':'family_and_cluster_connected_inner_stop_on_original_training_families','seed':20261206,
            'data':str(DATA),'registry':str(META),'splits':{},'unknown_or_excluded_rows':len(source)-len(registry)}
    for name,rows in cohorts.items():
        path=out/(name+'.jsonl')
        with path.open('w') as f:
            for r in rows:
                o=source[r['source_row_index']]
                if (r['name'],r['length'])!=(o['name'],len(o['seq'])):
                    raise ValueError('mismatched source row')
                record={**o,**{k:r[k] for k in ('sequence_id','family_id','cluster_id','source_row_index')}}
                f.write(json.dumps(record,separators=(',',':'))+'\n')
        report['splits'][name]={'sequences':len(rows),'families':len({r['family_id'] for r in rows}),
                                'cluster80':len({r['cluster_id'] for r in rows}),'jsonl':str(path)}
    (out/'family_training_split.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['splits']),flush=True)


if __name__=='__main__':
    main()
