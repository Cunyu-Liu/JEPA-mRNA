#!/usr/bin/env python3
"""Apply the released structRFM SSP model to full-length, sequence-only inputs."""
import argparse
import gzip
import json
from pathlib import Path
import sys


ADAPTER = Path('/home/rna_jev_foldnar_integration/tools')
METHOD = 'structrfm_bprna1m_v008'
MAX_NT = 511
WEIGHT_RELEASE_DAY = '2026-01-25'


def read_inputs(path):
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    if len({r['name'] for r in rows}) != len(rows):
        raise ValueError('duplicate sequence IDs')
    if any(set(r) != {'name', 'seq', 'length'} or len(r['seq']) != r['length'] for r in rows):
        raise ValueError('expected sequence-only inputs with exact full lengths')
    return rows


def run(input_path, output_path):
    sys.path.insert(0, str(ADAPTER))
    from run_structrfm_bprna_new_gpu_20261126 import configure_gpu, load_verified_interface, prepare_models
    from structrfm_official_recovery_20261126 import (
        ASSET_NAME, DEFAULT_ROOT, DEFAULT_SOURCE, INFERENCE_COMMIT, pairs_from_connects,
    )

    rows = read_inputs(input_path)
    excluded = {r['name']: r['length'] for r in rows if r['length'] > MAX_NT}
    torch, device, architecture = configure_gpu('0')
    load_verified_interface(DEFAULT_ROOT)
    checkpoint = DEFAULT_ROOT / ASSET_NAME
    model, tokenizer, encoder = prepare_models(DEFAULT_SOURCE, checkpoint, device)
    predictions = {}
    with torch.inference_mode():
        for r in rows:
            if r['name'] in excluded:
                continue
            seq = r['seq']
            ids = tokenizer('[CLS]' + seq)['input_ids']
            if len(ids) != len(seq) + 1 or len(ids) > MAX_NT + 1:
                raise ValueError('unexpected full-length tokenization for ' + r['name'])
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            embeddings = encoder(input_ids)
            _, _, structures = model((seq,), embeddings)
            connects = [int(k) for k in structures[0][1:]]
            predictions[r['name']] = pairs_from_connects(connects, seq)

    identity = {'source_commit': INFERENCE_COMMIT, 'checkpoint': str(checkpoint),
                'checkpoint_upload_day_utc': WEIGHT_RELEASE_DAY, 'maximum_full_length_nt': MAX_NT,
                'encoder_and_learned_scores': str(device), 'architecture': architecture,
                'native_decoder': 'MixedFold / CPU dynamic programming'}
    record = {'method': METHOD, 'inputs': str(input_path), 'identity': identity,
              'n': len(predictions), 'excluded_length': excluded, 'pairs': predictions}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + '.tmp')
    with gzip.open(temporary, 'wt') as handle:
        json.dump(record, handle, separators=(',', ':'))
    temporary.replace(output_path)
    print(f'{METHOD} completed {len(predictions)} full-length inputs, excluded {len(excluded)} by length.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.out)
