#!/usr/bin/env python3
"""Compare native CONTRAfold MEA and converged supervised heads on the same development families."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

from evaluate_family_resnet_energy import paired_result
from predict_temporal_baselines import classical
from score_temporal_frozen import summarize
from train_family_resnet_energy import ARMS, ROOT


def development(root):
    with (root / 'development.jsonl').open() as stream:
        return [dict(name=str(r['sequence_id']), seq=r['seq'].upper().replace('T', 'U'),
                     length=len(r['seq']), group=r['family_id'], pairs=r['pairs'],
                     observed=range(len(r['seq']))) for r in map(json.loads, stream)]


def fold_sequences(sequences):
    pairs, identity = classical(sequences, 'contrafold_mea')
    return {r['name']: p for r, p in zip(sequences, pairs, strict=True)}, identity


def predict(rows, directory, workers):
    inputs = sorted(({'name': r['name'], 'seq': r['seq']} for r in rows),
                    key=lambda r: (len(r['seq']), r['name']))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(fold_sequences, [inputs[i::workers] for i in range(workers)]))
    pairs = {name: edges for batch, _ in chunks for name, edges in batch.items()}
    if len(pairs) != len(rows):
        raise ValueError('CONTRAfold and development records have different coverage')
    result = summarize(rows, pairs, 'pairs')
    with gzip.open(directory / 'predictions.json.gz', 'wt') as stream:
        json.dump({'method': 'contrafold_mea', 'identity': chunks[0][1], 'pairs': pairs}, stream,
                  separators=(',', ':'))
    (directory / 'summary.json').write_text(json.dumps(result, separators=(',', ':')) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('per_sequence', 'group_f1')}))


def summarize_exposure(rows, directory):
    report = json.loads((directory / 'exposure' / 'classic.json').read_text())
    baseline = json.loads((directory / 'summary.json').read_text())
    group = {r['name']: r['group'] for r in rows}
    result = {}
    for source, count in report['target_rows'].items():
        exact, homologs = ({name for name, tags in report[key].items() if source in tags}
                           for key in ('exact', 'homology'))
        matched = exact | homologs
        affected = sorted({group[name] for name in matched})
        remaining = {r['group'] for r in rows} - set(affected)
        macro = sum(baseline['group_f1'][f] for f in remaining) / len(remaining)
        result[source] = {'source_records': count, 'exact_sequences': len(exact),
                          'detected_homologous_sequences': len(homologs), 'any_matched_sequences': len(matched),
                          'affected_families': affected, 'n_remaining_families': len(remaining),
                          'n_remaining_sequences': sum(g in remaining for g in group.values()),
                          'remaining_contrafold_family_mean': macro}
    (directory / 'exposure_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


def compare(rows, root, directory, seed):
    gate = json.loads((root / f'resnet_seed{seed}' / 'development_gate.json').read_text())
    baseline = json.loads((directory / 'summary.json').read_text())
    exposure = json.loads((directory / 'exposure_summary.json').read_text())['S-Processed-TRA']
    affected = set(exposure['affected_families'])
    clean_baseline = {f: v for f, v in baseline['group_f1'].items() if f not in affected}
    if gate['seed'] != seed or set(baseline['per_sequence']) != {r['name'] for r in rows}:
        raise ValueError('seed or development sequence coverage disagrees')
    result = {'seed': seed, 'baseline': 'contrafold_mea', 'n_sequences': len(rows),
              'reference_family_mean': baseline['family_group_mean'], 'heads': {}}
    for arm in ARMS:
        scores = gate['arms'][arm]
        if scores['n_sequences'] != len(rows) or scores['family_f1'].keys() != baseline['group_f1'].keys():
            raise ValueError('incompatible head and baseline development coverage')
        effect = paired_result(scores['family_f1'], baseline['group_f1'])
        no_match = {f: v for f, v in scores['family_f1'].items() if f not in affected}
        tp, fp, fn = (scores[k] for k in ('tp', 'fp', 'fn'))
        result['heads'][arm] = {**effect, 'family_mean': scores['family_mean'],
                                'micro_f1': scores['micro_f1'], 'micro_precision': tp / max(1, tp + fp),
                                'micro_recall': tp / max(1, tp + fn),
                                'whole_families_without_detected_S_Processed_match': {
                                    **paired_result(no_match, clean_baseline),
                                    'n_sequences': exposure['n_remaining_sequences'],
                                    'contrafold_mean': exposure['remaining_contrafold_family_mean'],
                                    'head_mean': sum(no_match.values()) / len(no_match)}}
    (directory / f'comparison_seed{seed}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--phase', choices=['predict', 'exposure', 'compare'], required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    directory = args.root / 'development_contrafold'
    directory.mkdir(exist_ok=True)
    rows = development(args.root)
    if args.phase == 'predict':
        predict(rows, directory, args.workers)
    elif args.phase == 'exposure':
        summarize_exposure(rows, directory)
    else:
        compare(rows, args.root, directory, args.seed)
