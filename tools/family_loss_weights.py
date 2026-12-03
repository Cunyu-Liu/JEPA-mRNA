#!/usr/bin/env python3
"""Account for family weights induced by the exact-length training batches."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from train_family_resnet_energy import Data, ROOT


def distribution(weights):
    total = sum(weights.values())
    prob = np.array(sorted((w / total for w in weights.values()), reverse=True))
    return {'top_one_share': float(prob[0]), 'top_ten_share': float(prob[:10].sum()),
            'families_for_half_of_mass': int(np.searchsorted(np.cumsum(prob), .5) + 1),
            'inverse_sum_squared_weights': float(1 / np.dot(prob, prob))}


def run(out):
    with (ROOT / 'fit.jsonl').open() as handle:
        rows = [json.loads(line) for line in handle]
    counts = Counter(r['family_id'] for r in rows)
    ids = {r['sequence_id'] for r in rows}
    report = {'input': str(ROOT / 'fit.jsonl'), 'training_seed': 0, 'n_sequences': len(rows),
              'n_families': len(counts), 'singleton_families': sum(n == 1 for n in counts.values()),
              'molecule_uniform': distribution(counts), 'family_uniform': distribution(dict.fromkeys(counts, 1)),
              'epochs': {}, 'per_family': {k: {'n': v} for k, v in counts.items()}}
    for epoch in (1, 2, 3):
        batches = Data.batches(None, rows, 20261206 + epoch)
        seen = set()
        weights = Counter()
        for batch in batches:
            for row in batch:
                seen.add(row['sequence_id'])
                weights[row['family_id']] += 1 / len(batch)
        if seen != ids or sum(map(len, batches)) != len(ids) or not math.isclose(sum(weights.values()), len(batches)):
            raise ValueError('the reconstructed pass omitted or repeated a sequence or batch coefficient')
        report['epochs'][str(epoch)] = {'batches': len(batches), **distribution(weights)}
        for family, weight in weights.items():
            report['per_family'][family][f'epoch_{epoch}_share'] = weight / len(batches)
    out.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_family'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
