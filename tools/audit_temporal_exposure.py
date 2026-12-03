#!/usr/bin/env python3
"""Compare locked PDB inputs with previously viewed structure sets, TR0 and the MUSES corpus."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile


ARCHIVE = Path('/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024')
HISTORICAL = ARCHIVE / 'data/structrfm_pretrain_clean/summary.json'
TR0 = ARCHIVE / 'source_corpora/BPfold_data.tar.gz'
CORPUS = ARCHIVE / 'audits/round48/structrfm_corpus.json'
MMSEQS = '/home/rna_pretrain_audit_env/bin/mmseqs'
CONTROL = 'source_positive_control'
CLASSIC_DATA = Path('/home/rna_jev/third_party/EternaFold/datasets_in_fasta_form/train_datasets')
CLASSIC_FILES = {'S-Processed-TRA': 'S-Processed-TRA.fasta',
                 'EternaFold-train-and-holdout': 'All_EternaFold_training_data.fasta'}


def jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def normalize(seq):
    return seq.upper().replace('T', 'U')


def bpseq_bases(handle, name):
    bases = []
    for line in handle:
        fields = line.split()
        if len(fields) >= 3 and fields[0].isdigit():
            if int(fields[0]) != len(bases) + 1 or len(fields[1]) != 1:
                raise ValueError('invalid BPSEQ positions in ' + name)
            bases.append(fields[1].decode('ascii'))
    return normalize(''.join(bases))


def source_records():
    previous = json.loads(HISTORICAL.read_text())['splits']
    for source, spec in previous.items():
        with open(spec['split']) as handle:
            for n, line in enumerate(handle):
                yield source, str(n), normalize(json.loads(line)['seq'])
    with tarfile.open(TR0, 'r|gz') as tar:
        for item in tar:
            if not (item.isfile() and '/bpRNA/TR0/' in item.name and item.name.endswith('.bpseq')):
                continue
            with tar.extractfile(item) as handle:
                yield 'TR0', Path(item.name).stem, bpseq_bases(handle, item.name)


def mxfold_records():
    source_dir = ARCHIVE / 'source_corpora/mxfold2'
    for split in ('TrainSetA', 'TrainSetB'):
        names = (source_dir / 'data' / (split + '.lst')).read_text().splitlines()
        for relative in names:
            with (source_dir / relative).open('rb') as handle:
                yield split, Path(relative).stem, bpseq_bases(handle, relative)


def classic_records():
    for source, filename in CLASSIC_FILES.items():
        with (CLASSIC_DATA / filename).open() as handle:
            fragments = []
            index = 0
            for line in handle:
                if line.startswith('>'):
                    if fragments:
                        yield source, str(index), normalize(''.join(fragments))
                        fragments = []
                    index += 1
                elif line.strip():
                    fragments.append(line.strip())
            if fragments:
                yield source, str(index), normalize(''.join(fragments))


def small_target(target, query_by_seq, records, expected):
    counts = defaultdict(int)
    exact = defaultdict(set)
    unknown = defaultdict(int)
    control = None
    with target.open('w') as handle:
        for source, label, sequence in records:
            counts[source] += 1
            if sequence in query_by_seq:
                exact[query_by_seq[sequence]].add(source)
            if not set(sequence) <= set('ACGU'):
                unknown[source] += 1
                sequence = ''.join(c if c in 'ACGU' else 'N' for c in sequence)
            elif control is None and 85 <= len(sequence) <= 130:
                control = sequence
            handle.write(f'>{source}|{label}\n{sequence}\n')
    if dict(counts) != expected:
        raise ValueError('source rows disagree with the archived sequence counts')
    return target, counts, exact, unknown, control


def muses_target(query_by_seq):
    spec = json.loads(CORPUS.read_text())
    target = Path(spec['fasta'])
    queries = {s.encode('ascii'): name for s, name in query_by_seq.items()}
    exact = defaultdict(set)
    count = 0
    control = None
    with target.open('rb') as handle:
        for header in handle:
            if not header.startswith(b'>'):
                raise ValueError('MUSES archive no longer has one FASTA sequence line per header')
            seq = next(handle).strip().upper().replace(b'T', b'U')
            if seq in queries:
                exact[queries[seq]].add('MUSES')
            if control is None and 85 <= len(seq) <= 130 and set(seq) <= set(b'ACGU'):
                control = seq.decode('ascii')
            count += 1
    if count != spec['n_sequences']:
        raise ValueError('MUSES search input differs in size from its extraction manifest')
    return target, {'MUSES': count}, exact, {}, control


def search(panel, out, source, development=None):
    input_path = development or panel / 'sensitivity_inputs.jsonl'
    inputs = jsonl(input_path)
    if development:
        inputs = [{'name': str(r['sequence_id']), 'seq': normalize(r['seq']), 'length': len(r['seq'])} for r in inputs]
    by_seq = {r['seq']: r['name'] for r in inputs}
    if len(by_seq) != len(inputs) or any(set(r) != {'name', 'seq', 'length'} for r in inputs):
        raise ValueError('expected the unduplicated sequence-only input file')
    out.mkdir(parents=True, exist_ok=True)
    if source == 'historical':
        expected = {k: v['raw_n'] for k, v in json.loads(HISTORICAL.read_text())['splits'].items()}
        expected['TR0'] = 10814
        target, counts, exact, unknown, control = small_target(out / 'history_and_tr0.fasta', by_seq, source_records(), expected)
    elif source == 'mxfold2':
        target, counts, exact, unknown, control = small_target(out / 'trainsetab.fasta', by_seq, mxfold_records(),
                                                               {'TrainSetA': 3166, 'TrainSetB': 1094})
    elif source == 'classic':
        target, counts, exact, unknown, control = small_target(out / 'classic_sources.fasta', by_seq, classic_records(),
                                                               {'S-Processed-TRA': 3439, 'EternaFold-train-and-holdout': 10239})
    else:
        target, counts, exact, unknown, control = muses_target(by_seq)
    if control is None:
        raise ValueError('missing a source-matched alignment control')
    query = out / (source + '_queries.fasta')
    with query.open('w') as handle:
        for seq, name in by_seq.items():
            handle.write(f'>{name}\n{seq}\n')
        handle.write(f'>{CONTROL}\n{control}\n')
    tsv = out / (source + '_hits.tsv')
    # MMseqs links temporary databases. The shared artifact filesystem cannot create those links.
    with tempfile.TemporaryDirectory(prefix='rna_temporal_' + source + '_') as work:
        limit = 300 if source == 'muses' else sum(counts.values())
        command = [MMSEQS, 'easy-search', str(query), str(target), str(tsv), work,
                   '--search-type', '3', '--min-seq-id', '0.8', '-c', '0.8', '--cov-mode', '0',
                   '--max-seqs', str(limit), '--threads', '6', '--split-memory-limit', '16G',
                   '--format-output', 'query,target,pident,alnlen,qlen,tlen,qstart,qend,tstart,tend,evalue,bits']
        with (out / (source + '.log')).open('a') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    hits = defaultdict(set)
    positive = False
    positive_sources = set()
    with tsv.open() as handle:
        for line in handle:
            name, label, ident, _, qlen, tlen, qs, qe, ts, te, *_ = line.split()
            qcov = (abs(int(qe) - int(qs)) + 1) / int(qlen)
            tcov = (abs(int(te) - int(ts)) + 1) / int(tlen)
            if min(qcov, tcov) < .8 or float(ident) < 80:
                continue
            if name == CONTROL:
                if float(ident) == 100 and min(qcov, tcov) == 1:
                    positive = True
                    positive_sources.add(label.split('|', 1)[0])
            else:
                hits[name].add('MUSES' if source == 'muses' else label.split('|', 1)[0])
    if not positive:
        raise ValueError('the source-matched full-length control was not recovered')
    if source == 'classic' and positive_sources != set(CLASSIC_FILES):
        raise ValueError('the shared S-Processed sequence was not recovered from both classic source files')
    report = {'source': source, 'input': str(input_path), 'target': str(target),
              'target_rows': counts, 'ambiguous_rows_in_historical_targets': unknown,
              'historical_registry': str(HISTORICAL), 'tr0_source': str(TR0), 'muses_manifest': str(CORPUS),
              'query_count': len(inputs), 'positive_control_recovered': positive, 'command': command,
              'exact': {k: sorted(v) for k, v in exact.items()}, 'homology': {k: sorted(v) for k, v in hits.items()}}
    if source == 'classic':
        report['fasta_sources'] = {k: str(CLASSIC_DATA / v) for k, v in CLASSIC_FILES.items()}
        report['positive_control_sources'] = sorted(positive_sources)
    (out / (source + '.json')).write_text(json.dumps(report, indent=2) + '\n')
    print(source, 'rows', dict(counts), 'exact queries', len(exact), 'homology queries', len(hits), flush=True)


def combine(panel, out):
    flags = defaultdict(set)
    for source in ('historical', 'muses'):
        report = json.loads((out / (source + '.json')).read_text())
        for match in ('exact', 'homology'):
            for name, refs in report[match].items():
                flags[name].update(refs)
    result = {'group_rule': 'exclude the entire locked group if any of its sequences has a qualifying match',
              'per_sequence_sources': {k: sorted(v) for k, v in flags.items()}, 'panels': {}}
    for panel_name in ('primary', 'sensitivity'):
        # Only group identifiers, length and names are used from the frozen chain manifest.
        rows = jsonl(panel / (panel_name + '_reference.jsonl'))
        historic = {r['group'] for r in rows if flags[r['name']] - {'TR0', 'MUSES'}}
        all_exposure = {r['group'] for r in rows if flags[r['name']]}
        clean_hist = [r['name'] for r in rows if r['group'] not in historic]
        modern = [r['name'] for r in rows if r['length'] <= 511 and r['group'] not in all_exposure]
        groups = {r['name']: r['group'] for r in rows}
        result['panels'][panel_name] = {'all_sequences': len(rows), 'all_groups': len(set(groups.values())),
            'historical_overlap_groups': sorted(historic), 'any_overlap_groups': sorted(all_exposure),
            'historical_undetected_names': clean_hist, 'historical_undetected_groups': len({groups[k] for k in clean_hist}),
            'modern_common_undetected_names': modern, 'modern_common_undetected_groups': len({groups[k] for k in modern})}
    (out / 'exposure_groups.json').write_text(json.dumps(result, indent=2) + '\n')
    for name, spec in result['panels'].items():
        print(name, 'history-undetected', len(spec['historical_undetected_names']), spec['historical_undetected_groups'],
              'common modern undetected', len(spec['modern_common_undetected_names']), spec['modern_common_undetected_groups'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=('historical', 'muses', 'mxfold2', 'classic', 'join'))
    parser.add_argument('--development', type=Path, help='Use training-side family-development sequences as queries.')
    args = parser.parse_args()
    if args.phase == 'join':
        combine(args.panel, args.out)
    else:
        search(args.panel, args.out, args.phase, args.development)
