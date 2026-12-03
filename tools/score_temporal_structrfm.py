#!/usr/bin/env python3
"""Compare structRFM with every registered method on their common full-length PDB inputs."""
import argparse
import gzip
import json
from pathlib import Path

from evaluate_family_resnet_energy import paired_result
from predict_temporal_structrfm import MAX_NT, METHOD, WEIGHT_RELEASE_DAY, read_inputs
from score_temporal_frozen import summarize


def load_report(path):
    with gzip.open(path, 'rt') as handle:
        return json.load(handle)


def compare(rows, predictions, reference):
    scores = {name: summarize(rows, pairs, reference) for name, pairs in predictions.items()}
    paired = {}
    for name in scores:
        if name != METHOD:
            effect = paired_result(scores[name]['group_f1'], scores[METHOD]['group_f1'])
            effect['n_groups'] = effect.pop('n_families')
            paired[name] = effect
    return {'methods': scores, 'method_minus_structrfm': paired}


def run(panel):
    joint = load_report(panel / 'external_results.json.gz')
    if joint['status'] != 'joint_external_evaluation':
        raise ValueError('the prespecified two-seed primary evaluation must be complete')
    methods = list(joint['panels']['primary']['pairs']['methods'])
    lock = json.loads((panel / 'panel_lock.json').read_text())
    exposure = json.loads((panel / 'additional_exposure/exposure_groups.json').read_text())
    input_path = Path(lock['panels']['sensitivity']['inputs'])
    inputs = read_inputs(input_path)
    supported = {r['name'] for r in inputs if r['length'] <= MAX_NT}
    excluded = {r['name']: r['length'] for r in inputs if r['length'] > MAX_NT}
    full = {r['name'] for r in inputs}
    predictions = {}
    for name in methods + [METHOD]:
        pred = load_report(panel / 'frozen_predictions' / (name + '.json.gz'))
        expected = supported if name == METHOD else full
        if pred['method'] != name or Path(pred['inputs']) != input_path or set(pred['pairs']) != expected:
            raise ValueError('wrong input set for ' + name)
        if name == METHOD and pred['excluded_length'] != excluded:
            raise ValueError('structRFM exclusions differ from frozen full-length rule')
        predictions[name] = pred['pairs']

    result = {'scope': 'supplementary_common_full_length_comparison', 'post_release_day_utc': WEIGHT_RELEASE_DAY,
              'maximum_full_length_nt': MAX_NT, 'long_sequence_exclusions': excluded, 'panels': {}}
    for name, spec in lock['panels'].items():
        with Path(spec['reference']).open() as handle:
            rows = [json.loads(line) for line in handle]
        common = [r for r in rows if r['name'] in supported]
        later = [r for r in common if r['release_date'][:10] > WEIGHT_RELEASE_DAY]
        audited_names = set(exposure['panels'][name]['modern_common_undetected_names'])
        undetected = [r for r in common if r['name'] in audited_names]
        if {r['name'] for r in undetected} != audited_names:
            raise ValueError('exposure-restricted inputs lie outside common full-length coverage')
        result['panels'][name] = {'registered_n': len(rows),
            'historical_undetected_n': len(exposure['panels'][name]['historical_undetected_names']),
            'historical_undetected_groups': exposure['panels'][name]['historical_undetected_groups']}
        for label, subset in [('full_length', common), ('full_length_after_checkpoint_upload', later),
                              ('full_length_groups_without_detected_exposure', undetected)]:
            result['panels'][name][label] = {
                ref: compare(subset, predictions, ref) for ref in ('pairs', 'raw_chemical_pairs')
            }
    target = panel / 'supplement_structrfm.json.gz'
    temporary = target.with_name(target.name + '.tmp')
    with gzip.open(temporary, 'wt') as handle:
        json.dump(result, handle, separators=(',', ':'), allow_nan=False)
    temporary.replace(target)
    print(f'Saved common-coverage comparisons to {target}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, required=True)
    run(parser.parse_args().panel)
