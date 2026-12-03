#!/usr/bin/env python3
"""Measure observed residues in each earlier RNA instance before selecting a DSSR reference."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path

import gemmi

from collect_rna_complex_temporal import download
from temporal_coordinate_units import RING


def check_entry(entry, instances, directory):
    result_file = directory/'coordinate_counts'/(entry+'.json')
    if result_file.exists():
        return json.loads(result_file.read_text())
    cif = directory/'coordinates'/(entry+'.cif.gz')
    if not cif.exists():
        download('https://files.rcsb.org/download/'+entry+'.cif.gz',cif)
    model = gemmi.read_structure(str(cif))[0]
    observed = defaultdict(set)
    mismatches = defaultdict(set)
    author = {}
    for chain in model:
        for residue in chain:
            label = residue.subchain
            if label not in instances or residue.label_seq is None:
                continue
            if label in author and author[label]!=chain.name:
                raise ValueError('label_asym_id links to multiple author chains in '+entry)
            author[label] = chain.name
            sequence = instances[label]['seq']
            index = int(residue.label_seq)-1
            if not 0 <= index < len(sequence) or residue.name in ('A','C','G','U') and residue.name!=sequence[index]:
                mismatches[label].add(index)
                continue
            atoms = {a.name for a in residue if a.occ>0}
            if "C1'" in atoms and len(atoms & RING)>=3:
                observed[label].add(index)
    entries = []
    for label, row in sorted(instances.items()):
        entries.append({'name':row['name'],'entity':row['entity'],'entry':entry,'label_asym':label,
                        'auth_chain':author.get(label),'length':len(row['seq']),'observed':len(observed[label]),
                        'mismatch_count':len(mismatches[label]),'release_date':row['date']})
    result = {'entry':entry,'instances':entries}
    result_file.write_text(json.dumps(result,separators=(',',':'))+'\n')
    return result


def run(directory, workers):
    with (directory/'screened_inputs.jsonl').open() as f:
        pool = {e:r for r in map(json.loads,f) for e in r['entities']}
    targets = defaultdict(dict)
    with gzip.open(directory/'entity_metadata.jsonl.gz','rt') as f:
        for entity in map(json.loads,f):
            ident=entity['entity']
            if ident not in pool:
                continue
            row=pool[ident]
            if row['seq']!=entity['sequence']:
                raise ValueError('sequence mismatch for '+ident)
            for label in entity['label_asym_ids']:
                targets[entity['entry']][label]={'name':row['name'],'seq':row['seq'],'entity':ident,'date':entity['date']}
    for folder in ('coordinates','coordinate_counts'):
        (directory/folder).mkdir(exist_ok=True)
    all_rows, errors = [], {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = {executor.submit(check_entry,k,v,directory):k for k,v in sorted(targets.items())}
        for i,job in enumerate(as_completed(jobs),1):
            try:
                all_rows.extend(job.result()['instances'])
            except Exception as error:
                errors[jobs[job]] = f'{type(error).__name__}: {error}'
            if i % 50==0:
                print('entries processed',i,'of',len(jobs),'errors',len(errors),flush=True)
    (directory/'coordinate_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    if errors:
        raise RuntimeError(f'{len(errors)} entries need coordinate retrieval or identity review')
    full=defaultdict(list)
    for row in all_rows:
        if row['observed']==row['length'] and row['mismatch_count']==0 and row['auth_chain'] is not None:
            full[row['name']].append(row)
    instances = {k:sorted(v,key=lambda a:(a['entry'],a['auth_chain'],a['label_asym'])) for k,v in sorted(full.items())}
    selected = {k:v[0] for k,v in instances.items()}
    summary={'requested_entries':len(targets),'screened_sequences':len({r['name'] for r in pool.values()}),
             'instances':len(all_rows),'complete_sequences':len(selected),'complete_instances':sum(map(len,instances.values())),
             'entries_required_for_primary_labels':len({r['entry'] for r in selected.values()}),
             'selected':selected,'all_complete_instances':instances}
    (directory/'complete_coordinates.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if isinstance(v,int)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    run(args.directory.resolve(),args.workers)
