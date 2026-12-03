#!/usr/bin/env python3
"""Inventory RNA polymers released in the year immediately before the sealed PDB study."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode


START = '2024-07-02'
END = '2025-07-02'
SEARCH = 'https://search.rcsb.org/rcsbsearch/v2/query'
GRAPH = 'https://data.rcsb.org/graphql'


def request(url, fields):
    raw = subprocess.check_output(['curl','--fail','--silent','--show-error','--location','--retry','2',
                                   '--connect-timeout','12','--max-time','70',url+'?'+urlencode(fields)])
    return json.loads(raw)


def inventory(directory):
    directory.mkdir(parents=True,exist_ok=True)
    cache = directory/'entity_batches'
    cache.mkdir(exist_ok=True)
    def terminal(attribute, operator, value):
        return {'type':'terminal','service':'text','parameters':{'attribute':attribute,'operator':operator,'value':value}}
    nodes=[terminal('rcsb_accession_info.initial_release_date','greater_or_equal',START+'T00:00:00Z'),
           terminal('rcsb_accession_info.initial_release_date','less',END+'T00:00:00Z'),
           terminal('entity_poly.rcsb_entity_polymer_type','exact_match','RNA')]
    query={'query':{'type':'group','logical_operator':'and','nodes':nodes},'return_type':'polymer_entity',
           'request_options':{'return_all_hits':True,'results_content_type':['experimental']}}
    search_path = directory/'rcsb_entity_ids.json'
    if not search_path.exists():
        result=request(SEARCH,{'json':json.dumps(query,separators=(',',':'))})
        ids=sorted({r['identifier'] for r in result['result_set']})
        if len(ids)!=result['total_count']:
            raise ValueError('incomplete RCSB polymer-entity search')
        search_path.write_text(json.dumps({'query':query,'ids':ids},indent=2)+'\n')
    ids=json.loads(search_path.read_text())['ids']

    def batch(args):
        index, expected=args
        path=cache/f'{index:04d}.json'
        if path.exists():
            entities=json.loads(path.read_text())
        else:
            query='{polymer_entities(entity_ids:'+json.dumps(expected,separators=(',',':'))+') {rcsb_id entity_poly {rcsb_entity_polymer_type pdbx_seq_one_letter_code_can} rcsb_polymer_entity_container_identifiers{entry_id entity_id asym_ids auth_asym_ids} entry {rcsb_id exptl{method} rcsb_accession_info{initial_release_date}}}}'
            response=request(GRAPH,{'query':query})
            if response.get('errors'):
                raise ValueError(str(response['errors']))
            entities=response['data']['polymer_entities']
            if {e['rcsb_id'] for e in entities}!=set(expected):
                raise ValueError('GraphQL dropped a requested entity')
            path.write_text(json.dumps(entities,separators=(',',':'))+'\n')
        if {e['rcsb_id'] for e in entities}!=set(expected):
            raise ValueError('cached batch differs from the selected release interval')
        return entities

    rows=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for chunk in pool.map(batch,enumerate([ids[i:i+40] for i in range(0,len(ids),40)])):
            for entity in chunk:
                entry=entity['entry']; poly=entity['entity_poly']; members=entity['rcsb_polymer_entity_container_identifiers']
                release=entry['rcsb_accession_info']['initial_release_date'][:10]
                if poly['rcsb_entity_polymer_type']!='RNA' or not START<=release<END or entry['rcsb_id']!=members['entry_id']:
                    raise ValueError('RCSB metadata disagree with search eligibility')
                seq=''.join(poly['pdbx_seq_one_letter_code_can'].split()).upper()
                rows.append({'entity':entity['rcsb_id'],'entry':entry['rcsb_id'],'date':release,'sequence':seq,
                             'methods':[v['method'] for v in entry['exptl']],'label_asym_ids':members['asym_ids'],
                             'auth_asym_ids':members['auth_asym_ids']})
    unique=defaultdict(list)
    for row in rows:
        unique[row['sequence']].append(row)
    accepted={seq:items for seq,items in unique.items() if 16<=len(seq)<=1022 and set(seq)<=set('ACGU')}
    with gzip.open(directory/'entity_metadata.jsonl.gz','wt') as f:
        for row in sorted(rows,key=lambda r:r['entity']):
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    with (directory/'candidate_inputs.jsonl').open('w') as f:
        for index,seq in enumerate(sorted(accepted,key=lambda seq:(len(seq),seq)),1):
            f.write(json.dumps({'name':f'older_{index:05d}','seq':seq,'length':len(seq),
                    'entities':sorted(r['entity'] for r in accepted[seq])},separators=(',',':'))+'\n')
    summary={'purpose':'earlier model-development data; sequence inventory before coordinates or prediction',
             'first_release_inclusive':START,'first_release_exclusive':END,'source_search':SEARCH,'source_metadata':GRAPH,
             'experimental_rna_entities':len(rows),'entries':len({r['entry'] for r in rows}),
             'unique_sequences':len(unique),'supported_unique_sequences':len(accepted),
             'supported_entities':sum(map(len,accepted.values())),
             'supported_entries':len({r['entry'] for items in accepted.values() for r in items}),
             'entity_counts_by_method':Counter(m for r in rows for m in r['methods'])}
    (directory/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    inventory(p.parse_args().directory)
