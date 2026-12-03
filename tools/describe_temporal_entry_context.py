#!/usr/bin/env python3
"""Describe deposited polymer context for RNA chains without using pairing or model scores."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from earlier_pdb_development_catalog import GRAPH, request


def run(late_manifest, earlier, output):
    with late_manifest.open() as f:
        late=list(csv.DictReader(f,delimiter='\t'))
    panels={}
    for label, rows in [('late_primary',[r for r in late if r['in_primary_panel']=='1']),('late_sensitivity',late)]:
        panels[label]=[{'name':r['sequence_id'],'entry':r['pdb_id'],'length':int(r['length_nt'])} for r in rows]
    selection=json.loads((earlier/'complete_coordinates.json').read_text())['selected']
    registry=json.loads((earlier/'development_label_summary.json').read_text())
    names=sorted(k for group in registry['members'] for k in group)
    panels['earlier_development']=[{'name':name,'entry':selection[name]['entry'],'length':selection[name]['length']} for name in names]
    ids=sorted({r['entry'] for rows in panels.values() for r in rows})
    entries={}
    for i in range(0,len(ids),35):
        batch=ids[i:i+35]
        query='{entries(entry_ids:'+json.dumps(batch,separators=(',',':'))+') {rcsb_id polymer_entities {entity_poly {rcsb_entity_polymer_type} rcsb_polymer_entity_container_identifiers {asym_ids}}}}'
        result=request(GRAPH,{'query':query})
        if result.get('errors'):
            raise ValueError(str(result['errors']))
        records=result['data']['entries']
        if {e['rcsb_id'] for e in records}!=set(batch):
            raise ValueError('missing RCSB entry metadata')
        for entry in records:
            counts=Counter()
            for entity in entry['polymer_entities']:
                kind=entity['entity_poly']['rcsb_entity_polymer_type']
                counts[kind]+=len(entity['rcsb_polymer_entity_container_identifiers']['asym_ids'])
            if counts['RNA']<1:
                raise ValueError('no RNA instance at '+entry['rcsb_id'])
            entries[entry['rcsb_id']]=counts
    summary={}
    for panel,rows in panels.items():
        counts=[entries[r['entry']] for r in rows]
        lengths=[r['length'] for r in rows]
        summary[panel]={'sequences':len(rows),'unique_entries':len({r['entry'] for r in rows}),
                'nt_range':[min(lengths),max(lengths)],'median_nt':median(lengths),
                'in_entries_with_protein':sum(c['Protein']>0 for c in counts),
                'in_entries_with_multiple_RNA_instances':sum(c['RNA']>1 for c in counts),
                'only_polymer_instance_is_one_RNA_chain':sum(sum(c.values())==1 for c in counts)}
    report={'source':GRAPH,'unit':'one representative per distinct RNA sequence in each fixed panel',
            'definition':'deposited asymmetric-unit polymer instances; does not establish physical contacts or a functional assembly',
            'panels':summary,'entries':entries}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('late_manifest',type=Path)
    p.add_argument('earlier',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    run(args.late_manifest,args.earlier,args.out)
