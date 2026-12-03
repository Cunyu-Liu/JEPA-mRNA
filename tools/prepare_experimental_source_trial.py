#!/usr/bin/env python3
"""Prepare matched experimental and sequence-predicted targets on the same training RNAs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

import numpy as np

from annotate_experimental_source_families import BASE, LINEAGE, SOURCE, read_gzip
from compare_development_contrafold import fold_sequences


RUN = BASE/'experimental_source_adaptation_20261204'
RFAM = BASE/'experimental_source_family_20261204'


def representatives():
    first = {}
    for row in read_gzip(LINEAGE/'pdb_candidate_clusters.jsonl.gz'):
        if row['status']=='new_to_fit_early_stop_and_development':
            cluster = row['cluster80']
            first[cluster] = min(first.get(cluster,row['source_row_index']),row['source_row_index'])
    chosen = {index:cluster for cluster,index in first.items()}
    rows = []
    with SOURCE.open() as stream:
        for index, record in enumerate(map(json.loads,stream)):
            if index in chosen:
                rows.append({'name':f'tr1c_{index}','source_row_index':index,'cluster80':chosen[index],
                             'seq':record['seq'].upper().replace('T','U'),'pairs':record['pairs']})
    if len(rows)!=len(chosen):
        raise ValueError('a chosen source row disappeared')
    return rows


def teacher(out, workers):
    rows = sorted(representatives(),key=lambda r:(len(r['seq']),r['name']))
    inputs = [{'name':r['name'],'seq':r['seq']} for r in rows]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        parts = list(executor.map(fold_sequences,[inputs[i::workers] for i in range(workers)]))
    pairs = {name:edges for batch,_ in parts for name,edges in batch.items()}
    if set(pairs)!={r['name'] for r in rows} or any(source!=parts[0][1] for _,source in parts):
        raise ValueError('native pseudo-label identity or coverage differs across workers')
    report = {'method':'CONTRAfold native default parameters and native MEA','identity':parts[0][1],
              'n_sequences':len(rows),'pairs':pairs}
    temporary = out/'teacher.json.gz.partial'
    with gzip.open(temporary,'wt') as stream:
        json.dump(report,stream,separators=(',',':'))
    temporary.replace(out/'teacher.json.gz')
    print('matched native teacher labels',len(rows),flush=True)


def split(out):
    forbidden, family_by_cluster = set(), defaultdict(set)
    for row in read_gzip(RFAM/'family_assignments.jsonl.gz'):
        if row['exclude_cluster_for_known_held_family_hit']:
            forbidden.add(row['cluster80'])
        if row['cm_family']:
            family_by_cluster[row['cluster80']].add(row['cm_family'])
    rows = [r for r in representatives() if r['cluster80'] not in forbidden]
    by_cluster = {r['cluster80']:r for r in rows}
    parent = {group:group for group in by_cluster}
    def root(group):
        while group!=parent[group]:
            parent[group] = parent[parent[group]]
            group=parent[group]
        return group
    seen={}
    for group in sorted(parent):
        for family in sorted(family_by_cluster[group]):
            if family in seen:
                a,b=root(group),root(seen[family])
                parent[max(a,b)]=min(a,b)
            else:
                seen[family]=group
    groups=defaultdict(list)
    for row in rows:
        row['source_group']=str(root(row['cluster80']))
        row['cm_families']=sorted(family_by_cluster[row['cluster80']])
        groups[row['source_group']].append(row)
    if len(groups)<2:
        raise ValueError('too few independent groups for training and early stopping')
    order=np.random.default_rng(20261207).permutation(sorted(groups)).tolist()
    sizes=np.cumsum([len(groups[k]) for k in order])
    stop_groups=set(order[:int(np.argmin(np.abs(sizes[:-1]-.15*len(rows))))+1])
    with gzip.open(out/'teacher.json.gz','rt') as f:
        pseudo=json.load(f)
    report={'seed':20261207,'source':str(SOURCE),'candidate_policy':'one lowest source-row ID per new 80% sequence cluster',
            'known_held_family_cluster_filter':str(RFAM/'source_family_summary.json'),'before_family_filter':pseudo['n_sequences'],
            'excluded_representatives':pseudo['n_sequences']-len(rows),'teacher':pseudo['identity'],'roles':{}}
    for role,is_stop in [('fit',False),('early_stop',True)]:
        selected=[r for r in rows if (r['source_group'] in stop_groups)==is_stop]
        with (out/(role+'.jsonl')).open('w') as stream:
            for row in selected:
                row['teacher_pairs']=pseudo['pairs'][row['name']]
                stream.write(json.dumps(row,separators=(',',':'))+'\n')
        report['roles'][role]={'molecules':len(selected),'groups':len({r['source_group'] for r in selected}),
            'with_cm_family':sum(bool(r['cm_families']) for r in selected),
            'unique_cm_families':len({f for r in selected for f in r['cm_families']})}
    (out/'split.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['roles']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('teacher','split'))
    parser.add_argument('--out',type=Path,default=RUN)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.phase=='teacher':
        teacher(args.out,args.workers)
    else:
        split(args.out)
