#!/usr/bin/env python3
"""Locate the aligned-versus-shuffled effect in already frozen family readout predictions."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np


def load_truth(report):
    ids = set(report['splits']['dev'].values()) | set(report['splits']['confirm'].values())
    with gzip.open(report['family_panel'], 'rt') as handle:
        needed = {r['source_row_index']: r for r in map(json.loads, handle) if r['sequence_id'] in ids}
    truth = {}
    with open(report['data']) as handle:
        for i, line in enumerate(handle):
            if i in needed:
                meta = needed[i]
                row = json.loads(line)
                if (row['name'], len(row['seq'])) != (meta['name'], meta['length']):
                    raise ValueError('family identity differs from original labels')
                truth[meta['sequence_id']] = {tuple(p) for p in row['pairs']}
    if truth.keys() != ids:
        raise ValueError('missing held-out references')
    return truth


def summarize(report, split, truth):
    totals = Counter()
    per_family = {}
    contrasts = []
    for family, seq_id in sorted(report['splits'][split].items()):
        reference = truth[seq_id]
        interior = {(i, j) for i, j in reference
                    if (i - 1, j + 1) in reference and (i + 1, j - 1) in reference}
        other = reference - interior
        record = {'id': seq_id, 'interior_reference': len(interior), 'other_reference': len(other)}
        totals['interior_reference'] += len(interior)
        totals['other_reference'] += len(other)
        for arm in ('aligned', 'shuffled'):
            original = report[split][arm]['per_family'][family]
            pairs = set(map(tuple, original['pred_pairs']))
            hits_in, hits_other = len(pairs & interior), len(pairs & other)
            fp = len(pairs - reference)
            if (seq_id, hits_in + hits_other, fp, len(reference) - hits_in - hits_other) != (
                    original['id'], original['tp'], original['fp'], original['fn']):
                raise ValueError('confusion counts differ for ' + seq_id)
            record[arm] = {'interior_hits': hits_in, 'other_hits': hits_other, 'fp': fp}
            for metric, value in record[arm].items():
                totals[arm + '_' + metric] += value
        if interior and other:
            di = (record['aligned']['interior_hits'] - record['shuffled']['interior_hits']) / len(interior)
            do = (record['aligned']['other_hits'] - record['shuffled']['other_hits']) / len(other)
            contrasts.append([di, do, di - do])
        per_family[family] = record

    values = np.asarray(contrasts)
    rng = np.random.default_rng(20261207)
    draws = rng.integers(0, len(values), size=(10000, len(values)))
    means = values.mean(axis=0)
    intervals = np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)
    effects = {name: {'mean': float(means[k]), 'ci95': intervals[:, k].tolist()}
               for k, name in enumerate(('interior_delta_recall', 'other_delta_recall', 'difference_in_deltas'))}
    return {'n_families': len(per_family), 'families_with_both_classes': len(values), 'totals': dict(totals),
            'aligned_minus_shuffled': effects, 'per_family': per_family}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    with gzip.open(args.probe, 'rt') as handle:
        probe = json.load(handle)
    truth = load_truth(probe)
    panels = {split: summarize(probe, split, truth) for split in ('dev', 'confirm')}
    passed = all(p['aligned_minus_shuffled']['difference_in_deltas']['ci95'][0] > 0 for p in panels.values())
    result = {'source': str(args.probe), 'reference': probe['data'], 'interval_seed': 20261207,
              'interior': 'both immediate nested neighbors occur in the reference',
              'both_interaction_lower_bounds_positive': passed, 'panels': panels}
    with gzip.open(args.out, 'wt') as handle:
        json.dump(result, handle, allow_nan=False, separators=(',', ':'))
    print(json.dumps({k: {key: val for key, val in p.items() if key != 'per_family'} for k, p in panels.items()}))


if __name__ == '__main__':
    main()
