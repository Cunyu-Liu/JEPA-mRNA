#!/usr/bin/env python3
"""Measure same-sequence annotation disagreements among the prospective training candidates."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median
import sys

import pandas as pd

from trace_tr1c_annotations import JSONL, TABLES, read_rows


def changed_partners(first, second):
    def partners(edges):
        return dict(e for i, j in edges for e in ((i, j), (j, i)))
    a, b = partners(first), partners(second)
    return sum(a[k] != b[k] for k in a.keys() & b.keys())


def run(directory):
    sys.path.insert(0, '/home/rna_jev/data/ss')
    from prepare_decision_data import _row_pairs, filter_raw_pairs, project_to_legal
    with gzip.open(directory/'pdb_candidate_clusters.jsonl.gz','rt') as stream:
        candidates = {r['source_row_index']: r['cluster80'] for r in map(json.loads,stream)
                      if r['status'] == 'new_to_fit_early_stop_and_development'}
    with gzip.open(directory/'lineage_rows.jsonl.gz','rt') as stream:
        expected = {r['index'] for r in map(json.loads,stream) if r['index'] in candidates and r['conflicting_input_sources']}
    source = {}
    for i, row in enumerate(read_rows(JSONL/'bprna_tr1c.jsonl')):
        if i in candidates:
            source[row['seq'].upper().replace('T','U')] = (i, frozenset(map(tuple,row['pairs'])))
    by_row = defaultdict(dict)
    inputs = json.loads((JSONL/'bprna_tr1.manifest.json').read_text())['inputs']
    for spec in inputs:
        path = JSONL/Path(spec['file']).name
        if path.stem == 'bprna_tr0':
            continue
        man = json.loads(path.with_suffix('.manifest.json').read_text())
        prov = man['provenance']
        frame = pd.read_pickle(TABLES / Path(prov['file']).name)
        for alt in read_rows(path):
            seq = alt['seq'].upper().replace('T','U')
            if seq not in source:
                continue
            i, target = source[seq]
            edges = frozenset(map(tuple,alt['pairs']))
            if target == edges:
                continue
            original = frame.loc[int(alt['name'].rsplit('#',1)[1])].to_dict()
            if original['set'] != prov['set'] or seq != ''.join(original['sequence']).upper().replace('T','U'):
                raise ValueError('source row identity mismatch')
            pairs, labels = _row_pairs(original,len(seq))
            kept, _ = filter_raw_pairs(seq,pairs,labels,pseudoknot_from_pk=prov['pseudoknot_source']=='pk',
                                       pair_type_policy=prov['pair_type_policy'],multiplet_policy=prov['multiplet_policy'],stats={})
            projected, _, _ = project_to_legal(len(seq),kept,min_loop=man['min_loop'])
            if edges != frozenset(projected):
                raise ValueError('projection mismatch in '+path.stem+'/'+alt['name'])
            key = (edges,bool(original['is_pdb']))
            if key not in by_row[i]:
                by_row[i][key] = {'source_marks_is_pdb':key[1], 'alternative_pairs':sorted(edges),
                    'true_reference_size':len(target),'shared':len(target & edges),
                    'pair_f1':2*len(target & edges)/(len(target)+len(edges)),
                    'n_changed_shared_partners':changed_partners(target,edges),'source_records':[]}
            by_row[i][key]['source_records'].append((path.stem,alt['name']))
    if set(by_row) != expected:
        raise ValueError('disagreement coverage differs from the original source lineage')
    flags = Counter()
    for alternatives in by_row.values():
        tags = {tag for _,tag in alternatives}
        flags['both' if len(tags)>1 else 'only_PDB_marked' if True in tags else 'only_unmarked'] += 1
    samples = {}
    for flag in (True,False):
        choices = {i:[o for (_,t),o in alts.items() if t==flag] for i,alts in by_row.items()}
        choices = {i:items for i,items in choices.items() if items}
        lows = [min(v['pair_f1'] for v in items) for items in choices.values()]
        samples['PDB_marked' if flag else 'unmarked'] = {'sequences':len(choices),
              'clusters':len({candidates[i] for i in choices}),'unique_sequence_structure_alternatives':sum(map(len,choices.values())),
              'median_within_sequence_minimum_pair_f1':median(lows) if lows else None,
              'sequences_with_any_changed_partner':sum(any(v['n_changed_shared_partners'] for v in items) for items in choices.values()),
              'sequences_with_minimum_pair_f1_below_0_8':sum(x < .8 for x in lows)}
    summary = {'candidate_sequences':len(candidates),'candidate_clusters':len(set(candidates.values())),
               'sequences_with_different_published_projected_target':len(by_row),
               'clusters_with_different_target':len({candidates[i] for i in by_row}),
               'sources_of_different_target':flags,'by_alternative_origin':samples,
               'interpretation':'The source marker describes provenance; a disagreement can reflect conformation, annotation or projection.'}
    with gzip.open(directory/'alternative_source_rows.jsonl.gz','wt') as stream:
        for i,alts in sorted(by_row.items()):
            stream.write(json.dumps({'index':i,'cluster80':candidates[i],'alternatives':list(alts.values())},separators=(',',':'))+'\n')
    (directory/'alternative_source_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    run(parser.parse_args().directory)
