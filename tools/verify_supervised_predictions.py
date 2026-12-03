#!/usr/bin/env python3
"""Recompute primary family effects directly from the saved structures and original labels."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np


def verify(data, structures, gate_path):
    with data.open() as stream:
        rows = {r['sequence_id']: (r['family_id'], set(map(tuple, r['pairs']))) for r in map(json.loads, stream)}
    with gzip.open(structures, 'rt') as stream:
        predictions = json.load(stream)
    gate = json.loads(gate_path.read_text())
    means, verified = {}, {}
    for arm, records in predictions.items():
        if records.keys() != rows.keys():
            raise ValueError('sequence IDs differ in ' + arm)
        family = defaultdict(list)
        hits = calls = truth_count = 0
        for ident, (fam, truth) in rows.items():
            record = records[ident]
            pairs = set(map(tuple, record['pairs']))
            tp = len(pairs.intersection(truth))
            if (record['family'], record['tp'], record['fp'], record['fn']) != (fam, tp, len(pairs)-tp, len(truth)-tp):
                raise ValueError('family or endpoint counts disagree at '+arm+'/'+ident)
            hits += tp; calls += len(pairs); truth_count += len(truth)
            family[fam].append(2*tp/(len(pairs)+len(truth)) if pairs or truth else 1.)
        means[arm] = {f:mean(v) for f,v in family.items()}
        macro = mean(means[arm].values()); micro = 2*hits/(calls+truth_count)
        declared = gate['arms'][arm]
        if abs(macro-declared['family_mean'])>1e-12 or abs(micro-declared['micro_f1'])>1e-12:
            raise ValueError('aggregated F1 differs for ' + arm)
        verified[arm] = {'tp':hits,'predicted':calls,'reference':truth_count,'family_mean':macro,'micro_f1':micro}
    names = sorted(means['aligned']); n = len(names)
    idx = np.random.default_rng(20261206).integers(n,size=(10000,n)); effects = {}
    for arm in ('no_energy','shuffled'):
        diffs = np.array([means['aligned'][f]-means[arm][f] for f in names])
        interval = np.quantile(np.mean(diffs[idx],axis=1),[.025,.975]); declared = gate['paired'][arm]
        if abs(diffs.mean()-declared['delta_macro'])>1e-12 or max(abs(interval-declared['ci95']))>1e-12:
            raise ValueError('whole-family uncertainty differs for ' + arm)
        effects[arm] = {'mean':float(diffs.mean()),'ci95':interval.tolist()}
    return {'n_sequences':len(rows),'n_families':n,'source':str(data),'predictions':str(structures),
            'arms':verified,'contrasts':effects,'verified':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('data','structures','gate','out'):
        parser.add_argument('--'+field,required=True,type=Path)
    args=parser.parse_args();report=verify(args.data,args.structures,args.gate)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['contrasts']))
