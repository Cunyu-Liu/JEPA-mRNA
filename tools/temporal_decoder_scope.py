#!/usr/bin/env python3
"""Measure how much of each frozen PDB reference the model's output rules can represent."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def summarize(path):
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    groups = defaultdict(list)
    total = available = 0
    affected = {}
    for row in rows:
        reference = sorted(map(tuple, row['pairs']))
        endpoints = [k for edge in reference for k in edge]
        if len(endpoints) != len(set(endpoints)):
            raise ValueError('reference has multiple partners in ' + row['name'])
        stack = []
        for i, j in reference:
            while stack and stack[-1] < i:
                stack.pop()
            if i >= j or (stack and j > stack[-1]) or row['seq'][i] + row['seq'][j] not in ('AU','UA','CG','GC','GU','UG'):
                raise ValueError('reference outside the registered nested chemical projection: ' + row['name'])
            stack.append(j)
        short = [(i, j) for i, j in reference if j - i <= 3]
        admissible = len(reference) - len(short)
        if short:
            affected[row['name']] = {'group': row['group'], 'too_close_pairs': short, 'reference_pairs': len(reference)}
        total += len(reference)
        available += admissible
        upper = 2 * admissible / (admissible + len(reference)) if reference else 1.
        groups[row['group']].append(upper)
    return {'n_sequences': len(rows), 'n_groups': len(groups), 'reference_pairs': total,
            'jointly_admissible_reference_pairs': available, 'too_close_pairs': total - available,
            'n_affected_sequences': len(affected), 'n_affected_groups': len({r['group'] for r in affected.values()}),
            'group_f1_upper_bound': mean(mean(v) for v in groups.values()), 'micro_f1_upper_bound': 2 * available / (total + available),
            'affected': affected}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = {k: summarize(args.panel / (k + '_reference.jsonl')) for k in ('primary','sensitivity')}
    args.out.write_text(json.dumps({'scope':'reference representability; no model predictions', 'panels': result}, indent=2) + '\n')
    for k, v in result.items():
        print(k, {name: value for name, value in v.items() if name != 'affected'})
