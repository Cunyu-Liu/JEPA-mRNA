#!/usr/bin/env python3
"""Trace each TR1c target to its source, then compare it with the original bpRNA-1m catalog."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
import zipfile


JSONL = Path('/root/rna_jepa_data/ss_data/jsonl')
BASE = Path('/teams/HoulabData_1788502323/liucunyu/foldnar')
FAMILY = BASE / 'family_supervised_heads_20261204'
TABLES = Path('/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024/source_corpora/RNAformer')
SOURCE_URL = 'https://bprna.cgrb.oregonstate.edu/bpRNA_1m/bpseqFiles.zip'


def read_rows(path):
    with path.open() as handle:
        yield from map(json.loads, handle)


def corpus():
    units = {r['source_row_index']: cohort for cohort in ('fit', 'early_stop', 'development')
             for r in read_rows(FAMILY / (cohort + '.jsonl'))}
    return {r['seq']: {'index': i, 'name': r['name'], 'cohort': units.get(i, 'outside_family_split'),
                       'pairs': frozenset(map(tuple, r['pairs']))}
            for i, r in enumerate(read_rows(JSONL / 'bprna_tr1c.jsonl'))}


def lineage(molecules, out):
    import pandas as pd
    sys.path.insert(0, '/home/rna_jev/data/ss')
    from prepare_decision_data import _row_pairs, filter_raw_pairs, project_to_legal

    inputs = json.loads((JSONL / 'bprna_tr1.manifest.json').read_text())['inputs']
    files = {}
    for spec in inputs:
        path = JSONL / Path(spec['file']).name
        manifest = json.loads(path.with_suffix('.manifest.json').read_text())
        provenance = manifest.get('provenance', {})
        files[path.stem] = {'input': str(path), 'manifest': str(path.with_suffix('.manifest.json')),
                            'source_table': Path(provenance.get('file', '')).name or None}
        for raw in read_rows(path):
            seq = raw['seq'].upper().replace('T', 'U')
            if seq not in molecules:
                continue
            dest = molecules[seq]
            edges = frozenset(map(tuple, raw['pairs']))
            if 'source' in dest:
                if edges != dest['pairs']:
                    dest.setdefault('conflicting_input_sources', set()).add(path.stem)
                continue
            if raw['name'] != dest['name'] or edges != dest['pairs']:
                raise ValueError('first source differs from the frozen corpus at row ' + str(dest['index']))
            dest['source'] = path.stem
        if path.stem == 'bprna_tr0':
            continue
        assigned = [(seq, r) for seq, r in molecules.items() if r.get('source') == path.stem]
        if not assigned:
            continue
        source_path = TABLES / files[path.stem]['source_table']
        frame = pd.read_pickle(source_path)
        for seq, row in assigned:
            original = frame.loc[int(row['name'].split('#')[-1])].to_dict()
            if original['set'] != provenance['set'] or ''.join(original['sequence']).upper().replace('T', 'U') != seq:
                raise ValueError('unmatched original dataframe row ' + row['name'])
            pairs, labels = _row_pairs(original, len(seq))
            selected, _ = filter_raw_pairs(seq, pairs, labels, pseudoknot_from_pk=provenance['pseudoknot_source'] == 'pk',
                                           pair_type_policy=provenance['pair_type_policy'],
                                           multiplet_policy=provenance['multiplet_policy'], stats={})
            kept, _, _ = project_to_legal(len(seq), selected, min_loop=manifest['min_loop'])
            if frozenset(kept) != row['pairs']:
                raise ValueError('reprojected original endpoints differ at ' + path.stem + '/' + row['name'])
            row['source_is_pdb'] = bool(original['is_pdb'])
        del frame

    counts = defaultdict(lambda: defaultdict(Counter))
    with gzip.open(out / 'lineage_rows.jsonl.gz', 'wt') as handle:
        for row in molecules.values():
            tags = sorted(row.get('conflicting_input_sources', set()))
            for cohort in ('all', row['cohort']):
                tally = counts[cohort][row['source']]
                tally['sequences'] += 1
                tally['has_alternative_input_structure'] += bool(tags)
                if 'source_is_pdb' in row:
                    tally['reproduced_from_dataframe'] += 1
                    tally['source_marks_is_pdb'] += row['source_is_pdb']
            record = {k: v for k, v in row.items() if k not in ('pairs', 'conflicting_input_sources')}
            handle.write(json.dumps({**record, 'conflicting_input_sources': tags}, separators=(',', ':')) + '\n')
    result = {'corpus': str(JSONL / 'bprna_tr1c.jsonl'), 'source_order': list(files), 'sources': files, 'counts': counts}
    (out / 'lineage_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(counts['all']))


def bpseq(data):
    bases, pairs = [], []
    for line in data.splitlines():
        fields = line.split()
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        i, base, j = int(fields[0]), fields[1], int(fields[2])
        if i != len(bases) + 1:
            raise ValueError('noncontiguous BPSEQ indices')
        bases.append(base)
        if j > i:
            pairs.append((i - 1, j - 1))
    return b''.join(bases).decode().upper().replace('T', 'U'), frozenset(pairs)


def coverage(out):
    with gzip.open(out / 'lineage_rows.jsonl.gz', 'rt') as stream:
        origins = {r['index']: r for r in map(json.loads, stream)}
    registry = BASE / 'model_dev_v1/tr1c_panel_records.jsonl.gz'
    clusters = defaultdict(set)
    candidates = []
    statuses = Counter()
    with gzip.open(registry, 'rt') as stream:
        for r in map(json.loads, stream):
            origin = origins[r['source_row_index']]
            group = r['cluster_id']
            if group is None:
                raise ValueError('missing sequence cluster at row ' + str(origin['index']))
            clusters[origin['cohort']].add(group)
            if origin.get('source_is_pdb') and origin['cohort'] == 'outside_family_split':
                statuses[r['family_status']] += 1
                candidates.append((origin['index'], origin['source'], group))
    held = clusters['early_stop'] | clusters['development']
    counts = Counter()
    by_category = defaultdict(set)
    with gzip.open(out / 'pdb_candidate_clusters.jsonl.gz', 'wt') as stream:
        for i, source, g in candidates:
            category = ('overlap_with_early_stop_or_development' if g in held else
                        'already_represented_in_fit' if g in clusters['fit'] else 'new_to_fit_early_stop_and_development')
            counts[category] += 1
            by_category[category].add(g)
            stream.write(json.dumps({'source_row_index': i, 'source_table': source, 'cluster80': g, 'status': category}) + '\n')
    result = {'registry': str(registry), 'source_table_marks_is_pdb_by_cohort':
              Counter(r['cohort'] for r in origins.values() if r.get('source_is_pdb')),
              'outside_family_split_pdb_source_rfam_status': statuses,
              'outside_family_split_source_pdb': {'sequences': len(candidates), 'clusters': len({r[2] for r in candidates})},
              'candidate_status': {k: {'sequences': n, 'clusters': len(by_category[k])} for k, n in counts.items()}}
    (out / 'pdb_candidate_coverage.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def catalog(molecules, archive, out):
    with gzip.open(out / 'lineage_rows.jsonl.gz', 'rt') as stream:
        origins = {r['index']: r['source'] for r in map(json.loads, stream)}
    matches = defaultdict(list)
    requested_names = {Path(r['name']).stem for r in molecules.values() if origins[r['index']] == 'bprna_tr0'}
    names = set()
    files = 0
    with zipfile.ZipFile(archive) as z:
        for path in z.infolist():
            stem = Path(path.filename).stem
            if not stem.startswith('bpRNA_') or not path.filename.lower().endswith('.bpseq') or '__MACOSX/' in path.filename:
                continue
            seq, pairs = bpseq(z.read(path))
            files += 1
            if stem in requested_names:
                names.add(stem)
            if seq in molecules:
                matches[seq].append((stem, pairs))
    if not files:
        raise ValueError('no bpRNA BPSEQ members found')
    counts = defaultdict(lambda: defaultdict(Counter))
    with gzip.open(out / 'catalog_rows.jsonl.gz', 'wt') as stream:
        for seq, row in molecules.items():
            src = origins[row['index']]
            found = matches[seq]
            same_seq_count = len(found)
            if src == 'bprna_tr0':
                name = Path(row['name']).stem
                found = [(k, v) for k, v in found if k == name]
                missing = 'name_sequence_mismatch' if name in names else 'name_absent'
            else:
                missing = 'sequence_absent'
            variants = {v for _, v in found}
            diffs = [{'id': name, 'project_only': len(row['pairs'] - v), 'official_only': len(v - row['pairs'])}
                     for name, v in found]
            if not variants:
                status = missing
            elif len(variants) > 1:
                status = 'multiple_official_structures'
            else:
                official = next(iter(variants))
                if row['pairs'] == official:
                    status = 'exact_raw_pairs'
                elif row['pairs'] <= official:
                    status = 'strict_subset_of_raw'
                else:
                    status = 'contains_pairs_absent_from_raw'
            for cohort in ('all', row['cohort']):
                tally = counts[cohort][src]
                tally['total'] += 1
                tally[status] += 1
                if variants:
                    tally['with_exact_sequence_and_required_identity'] += 1
                    tally['project_pair_count_on_matches'] += len(row['pairs'])
                    tally['min_project_only_pairs'] += min(d['project_only'] for d in diffs)
                    tally['max_project_only_pairs'] += max(d['project_only'] for d in diffs)
            stream.write(json.dumps({'row': row['index'], 'cohort': row['cohort'], 'source': src, 'name': row['name'],
                                     'status': status, 'same_sequence_source_ids': same_seq_count,
                                     'distinct_eligible_structures': len(variants), 'references': diffs}, separators=(',', ':')) + '\n')
    result = {'official_release': SOURCE_URL, 'archive': str(archive), 'bpseq_records': files,
              'identity': 'TR0 requires same source ID and normalized sequence. RNAformer rows require the full normalized sequence.',
              'counts': counts}
    (out / 'catalog_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'official_records': files, 'results': counts['all']}))


def missing_pairs(molecules, archive, out):
    """Classify individually addable source pairs while fixing all existing training pairs."""
    with gzip.open(out / 'catalog_rows.jsonl.gz', 'rt') as stream:
        unique = {r['row']: (r['source'], r['references'][0]['id']) for r in map(json.loads, stream)
                  if r['distinct_eligible_structures'] == 1}
    counts = defaultdict(lambda: defaultdict(Counter))
    chemicals = {'AU', 'UA', 'GC', 'CG', 'GU', 'UG'}
    with zipfile.ZipFile(archive) as z, gzip.open(out / 'missing_legal_pairs.jsonl.gz', 'wt') as stream:
        for sequence, row in molecules.items():
            if row['index'] not in unique:
                continue
            source, name = unique[row['index']]
            seq, raw = bpseq(z.read('bpseqFiles/' + name + '.bpseq'))
            if seq != sequence:
                raise ValueError('official sequence mismatch for ' + name)
            retained = row['pairs']
            occupied = {i for edge in retained for i in edge}
            reasons = Counter()
            addable = []
            for i, j in sorted(raw - retained):
                if seq[i] + seq[j] not in chemicals:
                    reasons['unsupported_chemistry'] += 1
                elif j - i <= 3:
                    reasons['insufficient_loop_length'] += 1
                elif i in occupied or j in occupied:
                    reasons['occupied_endpoint'] += 1
                elif any(a < i < b < j or i < a < j < b for a, b in retained):
                    reasons['crosses_current_pair'] += 1
                else:
                    addable.append((i, j))
            reasons['individually_addable'] = len(addable)
            if sum(reasons.values()) != len(raw - retained):
                raise ValueError('missing source pairs did not partition')
            for cohort in ('all', row['cohort']):
                tally = counts[cohort][source]
                tally['molecules'] += 1
                tally['raw_pairs'] += len(raw)
                tally['project_pairs'] += len(retained)
                tally['shared_pairs'] += len(raw & retained)
                tally['molecules_with_addable_pairs'] += bool(addable)
                tally.update(reasons)
            stream.write(json.dumps({'row': row['index'], 'source_id': name, 'group': row['cohort'],
                                     'reasons': reasons, 'addable': addable}, separators=(',', ':')) + '\n')
    result = {'scope': 'one distinct official structure conditional on the registered identity rule',
              'rule': 'classify raw-only pairs in chemistry, span, occupied endpoint, crossing order; all model target pairs held fixed',
              'counts': counts}
    (out / 'missing_legal_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    for cohort, sources in counts.items():
        total = Counter()
        for tally in sources.values():
            total.update(tally)
        print(cohort, dict(total), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=('lineage', 'coverage', 'catalog', 'missing'), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == 'lineage':
        lineage(corpus(), args.out)
    elif args.phase == 'coverage':
        coverage(args.out)
    elif args.phase == 'catalog':
        catalog(corpus(), args.out / 'bpseqFiles.zip', args.out)
    else:
        missing_pairs(corpus(), args.out / 'bpseqFiles.zip', args.out)
