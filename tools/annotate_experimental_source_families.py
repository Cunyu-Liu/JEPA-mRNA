#!/usr/bin/env python3
"""Assess Rfam family support for training records marked as PDB-derived."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess


BASE = Path('/teams/HoulabData_1788502323/liucunyu/foldnar')
SOURCE = Path('/root/rna_jepa_data/ss_data/jsonl/bprna_tr1c.jsonl')
LINEAGE = BASE / 'tr1c_official_provenance_20261204'
REGISTRY = BASE / 'model_dev_v1/tr1c_panel_records.jsonl.gz'
FIT = BASE / 'family_supervised_heads_20261204'


def read_gzip(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)


def prepare(out):
    origins = {r['index']: r for r in read_gzip(LINEAGE / 'lineage_rows.jsonl.gz') if r.get('source_is_pdb')}
    candidates = {r['source_row_index']: r['status'] for r in read_gzip(LINEAGE / 'pdb_candidate_clusters.jsonl.gz')}
    registry = {r['source_row_index']: r for r in read_gzip(REGISTRY) if r['source_row_index'] in origins}
    out.mkdir(parents=True, exist_ok=True)
    with SOURCE.open() as stream, (out/'inputs.fa').open('w') as fasta, (out/'input_metadata.jsonl').open('w') as meta:
        for i, row in enumerate(map(json.loads, stream)):
            if i not in origins:
                continue
            src, reg = origins[i], registry[i]
            seq = row['seq'].upper().replace('T', 'U')
            if row['name'] != src['name'] or len(seq) != reg['length']:
                raise ValueError('source and registry disagree at ' + str(i))
            name = f'tr1c_{i}'
            fasta.write(f'>{name}\n{seq}\n')
            record = {'id': name, 'source_row_index': i, 'length': len(seq), 'source': src['source'],
                      'cohort': src['cohort'], 'cluster80': reg['cluster_id'], 'exact_family': reg['family_id'],
                      'candidate_status': candidates.get(i)}
            meta.write(json.dumps(record) + '\n')
    print('RNAformer training records marked is_pdb:', len(origins))


def summarize(out):
    with (out/'input_metadata.jsonl').open() as f:
        rows = {r['id']: r for r in map(json.loads, f)}
    with (out/'hits.tbl').open() as f:
        hits = defaultdict(list)
        finished = False
        for line in f:
            if line.startswith('#'):
                if line.strip() == '# [ok]':
                    finished = True
                continue
            fields = line.split()
            if not fields:
                continue
            name, family = fields[0], fields[3]
            lo, hi = int(fields[7]), int(fields[8])
            if fields[9] != '+' or name not in rows or not family.startswith('RF') or not 1 <= lo <= hi <= rows[name]['length']:
                raise ValueError('unrecognized Infernal hit: ' + line)
            if fields[16] == '!':
                hits[name].append({'family': family, 'from': lo, 'to': hi, 'score': float(fields[14]),
                                   'coverage': (hi-lo+1)/rows[name]['length']})
        if not finished:
            raise ValueError('incomplete Infernal results')

    family_roles = {}
    for cohort in ('fit', 'early_stop', 'development'):
        with (FIT/(cohort+'.jsonl')).open() as f:
            for row in map(json.loads, f):
                family_roles[row['family_id']] = cohort
    counts, accuracy = defaultdict(Counter), Counter()
    contaminated_clusters = set()
    for name, row in rows.items():
        matches = hits[name]
        families = {m['family'] for m in matches}
        full = {m['family'] for m in matches if m['coverage'] >= .8}
        if len(families) > 1:
            status = 'multiple_families'
        elif full:
            status = 'single_family_full_length_support'
        elif matches:
            status = 'partial_only'
        else:
            status = 'no_gathering_threshold_hit'
        family = next(iter(full)) if status == 'single_family_full_length_support' else None
        row.update(cm_status=status, cm_family=family, cm_family_cohort=family_roles.get(family), hits=matches)
        counts['all'][status] += 1
        counts[row['candidate_status'] or row['cohort']][status] += 1
        if row['cohort'] in ('fit', 'early_stop', 'development'):
            correct = family == row['exact_family']
            accuracy['known_exact'] += 1
            accuracy['uniquely_supported'] += int(family is not None)
            accuracy['unique_agrees_with_exact'] += int(correct)
        if any(family_roles.get(f) in ('early_stop', 'development') for f in families):
            contaminated_clusters.add(row['cluster80'])
    new = [r for r in rows.values() if r['candidate_status'] == 'new_to_fit_early_stop_and_development']
    safe = [r for r in new if r['cm_family'] and r['cluster80'] not in contaminated_clusters]
    by_family = Counter(r['cm_family'] for r in safe)
    by_role = Counter(r['cm_family_cohort'] or 'absent_in_exact_partitions' for r in safe)
    new_hit_groups = {r['cluster80'] for r in new} & contaminated_clusters
    summary = {'release':'14.9','model_url':'https://ftp.ebi.ac.uk/pub/databases/Rfam/14.9/Rfam.cm.gz',
               'sequence_source':str(SOURCE),'unique_criterion':'one GA-supported family, one hit covers >=80% of the query',
               'assignment_counts':counts,'known_exact_controls':accuracy,'additional_training_candidates':len(new),
               'new_candidate_clusters_with_held_family_hit':len(new_hit_groups),
               'new_candidate_rows_in_those_clusters':sum(r['cluster80'] in new_hit_groups for r in new),
               'new_unique_after_excluding_clusters_with_any_held_family_hit':{'molecules':len(safe),'families':len(by_family),
                    'clusters':len({r['cluster80'] for r in safe}),'by_existing_cohort':by_role,'family_sizes':by_family}}
    with gzip.open(out/'family_assignments.jsonl.gz','wt') as stream:
        for row in rows.values():
            row['exclude_cluster_for_known_held_family_hit'] = row['cluster80'] in contaminated_clusters
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
    (out/'source_family_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({'controls':accuracy,'candidate_molecules':len(safe),'candidate_families':len(by_family)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare','search','summarize'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--cmsearch', default='cmsearch')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if args.phase == 'search':
        directory = args.directory.resolve()
        pending = directory/'hits.tbl.partial'
        command = [args.cmsearch, '--cpu', str(args.threads), '--rfam', '--cut_ga', '--nohmmonly',
                   '--toponly', '--noali', '--tblout', str(pending), '-o', '/dev/null',
                   str(directory/'resources/Rfam.cm'), str(directory/'inputs.fa')]
        print(' '.join(command), flush=True)
        subprocess.run(command, check=True)
        pending.replace(directory/'hits.tbl')
        summarize(directory)
    elif args.phase == 'prepare':
        prepare(args.directory)
    else:
        summarize(args.directory)
