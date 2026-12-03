#!/usr/bin/env python3
"""Export the locked PDB chain identities, experimental provenance and coverage without pair labels."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from temporal_panel_eligibility import ROOT


def run(panel, output):
    metadata = json.loads((ROOT / 'metadata_frozen.json').read_text())['records']
    entities = {r['identifier']: r for r in metadata}
    with (panel / 'primary_reference.jsonl').open() as handle:
        primary = {r['name']: r for r in map(json.loads, handle)}
    with (panel / 'sensitivity_reference.jsonl').open() as handle:
        sensitivity = list(map(json.loads, handle))
    entries = {}
    rows = []
    for record in sensitivity:
        name, entry = record['name'], record['pdb_entry']
        if entry not in entries:
            data = json.loads((ROOT / 'full_labels_v1' / entry / 'labels.json').read_text())
            entries[entry] = {chain['id']: chain for chain in data['chains']}
        chain = entries[entry][record['pdb_chain']]
        source = [entities[f'{entry}_{entity}'] for entity in chain['entity_ids']]
        if any(s['initial_release_date'] != record['release_date'] or s['sequence'] != record['seq'] for s in source):
            raise ValueError('chain metadata disagrees with frozen sequence or release date: ' + name)
        if name in primary and primary[name]['pdb_chain'] != record['pdb_chain']:
            raise ValueError('primary and sensitivity panels selected different chains for ' + name)
        n_observed = len(record['observed'])
        if abs(n_observed / record['length'] - record['coverage']) > 1e-12:
            raise ValueError('observation mask disagrees with reported coverage: ' + name)
        rows.append({'sequence_id': name, 'in_primary_panel': int(name in primary),
                     'primary_group': primary[name]['group'] if name in primary else '',
                     'sensitivity_group': record['group'], 'pdb_id': entry, 'author_chain': chain['auth_chain'],
                     'label_asym_ids': ','.join(chain['asym_ids']), 'entity_ids': ','.join(map(str, chain['entity_ids'])),
                     'initial_release_utc': record['release_date'], 'experimental_method': source[0]['method'],
                     'resolution_angstrom': ','.join(map(str, source[0]['resolution_combined'] or [])),
                     'length_nt': record['length'], 'observed_nt': n_observed,
                     'observed_fraction': f"{record['coverage']:.6f}", 'rcsb_entry': f'https://www.rcsb.org/structure/{entry}'})
    if {r['sequence_id'] for r in rows if r['in_primary_panel']} != primary.keys():
        raise ValueError('missing primary entries')
    rows.sort(key=lambda r: (-r['in_primary_panel'], r['initial_release_utc'], r['pdb_id'], r['author_chain']))
    with output.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for label, selected in [('primary', [r for r in rows if r['in_primary_panel']]), ('sensitivity', rows)]:
        print(label, len(selected), 'chains in', len({r['pdb_id'] for r in selected}), 'entries',
              dict(Counter(r['experimental_method'] for r in selected)),
              'multiple label asymmetries:', sum(',' in r['label_asym_ids'] for r in selected))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    run(args.panel, args.out)
