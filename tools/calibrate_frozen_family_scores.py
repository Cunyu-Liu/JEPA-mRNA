#!/usr/bin/env python3
"""Test motif placement conditional on a fixed, fully supervised RNA pair score."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_family_resnet_energy import paired_result
from family_motif_probe import nussinov_map, valid_pair_mask
from train_family_resnet_energy import ARMS, ROOT, TRIAL, Data, EnergyHead, scores


OUT = ROOT.parent / 'conditional_family_scores_20261204'
RIDGE = .001
TOL = 1e-7
CHUNK = 65536


@torch.inference_mode()
def get_base_scores(data, model, cohort, directory, seed, epoch):
    path = directory / (cohort + '_base_logits.npz')
    rows = data.rows[cohort]
    ids = [r['sequence_id'] for r in rows]
    if not path.exists():
        by_id = {}
        for batch_rows in data.batches(rows):
            values = scores(model, data.batch(batch_rows), 'no_energy').cpu().numpy()
            start = 0
            for row in batch_rows:
                end = start + len(data.candidate(row)[0])
                by_id[row['sequence_id']] = values[start:end]
                start = end
            if start != len(values):
                raise ValueError('base logit offsets did not cover a native batch')
        chunks = [by_id[k] for k in ids]
        offsets = np.cumsum([0] + [len(v) for v in chunks], dtype=np.int64)
        temporary = path.with_suffix('.partial.npz')
        np.savez(temporary, ids=np.asarray(ids), offsets=offsets, values=np.concatenate(chunks),
                 seed=seed, epoch=epoch, trial=TRIAL)
        temporary.replace(path)
    with np.load(path, allow_pickle=False) as f:
        if f['ids'].tolist() != ids or (int(f['seed']), int(f['epoch']), str(f['trial'])) != (seed, epoch, TRIAL):
            raise ValueError('base logit file disagrees with the frozen checkpoint or cohort')
        offsets, values = f['offsets'], f['values']
    if offsets[-1] != len(values) or (not np.isfinite(values).all()):
        raise ValueError('invalid frozen score array')
    print(cohort, 'scored', len(rows), 'molecules and', len(values), 'candidates', flush=True)
    return {k: values[offsets[i]:offsets[i+1]] for i, k in enumerate(ids)}


def calibration_arrays(data, base):
    rows = data.rows['early_stop']
    sizes = Counter(r['family_id'] for r in rows)
    features, targets, weights = [], [], []
    for r in rows:
        _, _, y, within, aligned, shuffled = data.candidate(r)
        b = base[r['sequence_id']]
        features.append(np.column_stack((b, aligned, shuffled)))
        targets.append(y)
        weights.append(within.astype(np.float64) / (len(sizes)*sizes[r['family_id']]))
    return np.concatenate(features), np.concatenate(targets), np.concatenate(weights)


def design(features, arm):
    one = torch.ones_like(features[:, :1])
    if arm == 'no_energy':
        return torch.cat((one, features[:, :1]), dim=1)
    energy = features[:, 1:3] if arm == 'aligned' else features[:, 3:5]
    return torch.cat((one, features[:, :1], energy), dim=1)


def fit(arrays, arm):
    features, targets, weights = arrays
    width = 2 if arm == 'no_energy' else 4
    center = torch.zeros(width, dtype=torch.float64, device='cuda'); center[1] = 1.
    theta = center.clone()
    eye = torch.eye(width, dtype=torch.float64, device='cuda')

    def objective(p, derivatives):
        diff = p - center
        loss = (RIDGE/2) * diff.square().sum()
        grad, hessian = RIDGE * diff, RIDGE * eye
        for lo in range(0, len(targets), CHUNK):
            span = slice(lo, lo + CHUNK)
            x = design(torch.as_tensor(features[span], device='cuda', dtype=torch.float64), arm)
            y = torch.as_tensor(targets[span], device='cuda', dtype=torch.float64)
            w = torch.as_tensor(weights[span], device='cuda', dtype=torch.float64)
            z = x @ p
            loss += (w * F.binary_cross_entropy_with_logits(z, y, reduction='none')).sum()
            if derivatives:
                prob = z.sigmoid()
                grad += x.T @ (w * (prob - y))
                curvature = w * prob * (-z).sigmoid()
                hessian += x.T @ (curvature[:, None] * x)
        return float(loss), grad, hessian

    history = []
    while True:
        value, gradient, hessian = objective(theta, True)
        norm = float(gradient.abs().max())
        history.append({'objective': value, 'max_abs_gradient': norm})
        if not np.isfinite([value, norm]).all():
            raise RuntimeError('nonfinite calibration objective or gradient')
        if norm <= TOL:
            return {'coefficients': theta.tolist(), 'history': history, 'stop': 'maximum_absolute_gradient'}
        step = torch.linalg.solve(hessian, gradient)
        scale = 1.
        decrease = float(gradient @ step)
        while True:
            candidate = theta - scale * step
            if torch.equal(candidate, theta):
                raise RuntimeError('Newton solve stalled above the registered tolerance')
            trial, _, _ = objective(candidate, False)
            if trial <= value - .0001 * scale * decrease:
                theta = candidate
                break
            scale *= .5


def decoded(r, i, j, values):
    n = len(r['seq']); matrix = np.full((n,n), -np.inf)
    matrix[i,j] = values
    return set(nussinov_map(matrix, valid_pair_mask(r['seq'])))


def check_base_path(data, raw, original):
    rows = sorted(data.rows['development'], key=lambda r: (len(r['seq']),r['sequence_id']))
    checks = []
    for index in np.linspace(0, len(rows)-1, 8, dtype=int):
        row = rows[index]; k = row['sequence_id']; i,j = data.candidate(row)[:2]
        pairs = decoded(row, i, j, raw[k])
        if pairs != set(map(tuple, original[k]['pairs'])):
            raise ValueError('frozen no-energy path differs from the original at ' + k)
        checks.append({'id': k, 'length': len(row['seq']), 'pairs': len(pairs)})
    return checks


@torch.inference_mode()
def evaluate(data, raw, fits, out, seed, checks):
    coefs = {a: torch.tensor(fits[a]['coefficients'], device='cuda', dtype=torch.float64) for a in ARMS}
    predictions = {a: {} for a in ARMS}
    groups = {a: defaultdict(list) for a in ARMS}
    totals = {a: np.zeros(3,dtype=np.int64) for a in ARMS}
    for index, r in enumerate(data.rows['development'],1):
        i,j,_,_,aligned,shuffled = data.candidate(r); k = r['sequence_id']
        x = torch.as_tensor(np.column_stack((raw[k], aligned, shuffled)), device='cuda', dtype=torch.float64)
        for arm in ARMS:
            values = (design(x,arm) @ coefs[arm]).cpu().numpy()
            predicted = decoded(r,i,j,values); truth = r['truth']; tp = len(predicted & truth)
            fp,fn = len(predicted)-tp, len(truth)-tp
            f1 = 2*tp/(2*tp+fp+fn) if truth or predicted else 1.
            predictions[arm][k] = {'family': r['family_id'], 'pairs': sorted(predicted),'tp': tp,'fp': fp,'fn': fn,'f1': f1}
            groups[arm][r['family_id']].append(f1); totals[arm] += (tp,fp,fn)
        if index % 1000 == 0:
            print('decoded development molecules',index,flush=True)
    report = {'trial':'conditional_frozen_supervised_score','seed':seed,'arms':{},'base_path_readback':checks}
    for arm in ARMS:
        means = {f: float(np.mean(v)) for f,v in groups[arm].items()}; tp,fp,fn = map(int,totals[arm])
        report['arms'][arm] = {'family_f1': means,'family_mean':float(np.mean(list(means.values()))),
                               'n_families':len(means),'n_sequences':len(predictions[arm]),'tp':tp,'fp':fp,'fn':fn,
                               'micro_f1':2*tp/(2*tp+fp+fn)}
    means = report['arms']['aligned']['family_f1']
    report['paired'] = {a:paired_result(means,report['arms'][a]['family_f1']) for a in ('no_energy','shuffled')}
    report['passed'] = all(v['delta_macro'] >= .02 and v['ci95'][0] > 0 for v in report['paired'].values())
    with gzip.open(out/'development_pairs.json.gz','wt') as handle:
        json.dump(predictions,handle,separators=(',',':'))
    (out/'development_gate.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('conditional gate',report['passed'],report['paired'],flush=True)


def main(seed):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_UNAVAILABLE_ABORT')
    torch.set_grad_enabled(False)
    original = ROOT / f'resnet_seed{seed}'
    convergence = json.loads((original/'convergence.json').read_text())
    if convergence['status'] != 'all_arms_converged':
        raise ValueError('the supervised backbone has not converged')
    state = torch.load(original/'no_energy.pt',map_location='cpu',weights_only=False)
    epoch = convergence['best_epoch']['no_energy']
    if (state['trial'],state['seed'],state['arm'],state['epoch']) != (TRIAL,seed,'no_energy',epoch):
        raise ValueError('wrong frozen no-energy checkpoint')
    out = OUT / f'seed{seed}'; out.mkdir(parents=True,exist_ok=True)
    data = Data(('early_stop','development')); model = EnergyHead().cuda().eval()
    model.load_state_dict(state['state_dict']); del state
    print('frozen backbone',str(original/'no_energy.pt'),epoch,torch.cuda.get_device_name(0),flush=True)
    train = get_base_scores(data,model,'early_stop',out,seed,epoch)
    fit_path = out/'calibration_fit.json'
    if not fit_path.exists():
        arrays = calibration_arrays(data,train); fits = {}
        for arm in ARMS:
            fits[arm] = fit(arrays,arm)
            print(arm,fits[arm]['coefficients'],fits[arm]['history'][-1],flush=True)
        record = {'seed':seed,'backbone_epoch':epoch,'base_checkpoint':str(original/'no_energy.pt'),
                  'n_sequences':len(train),'n_families':len({r['family_id'] for r in data.rows['early_stop']}),
                  'n_pairs':len(arrays[1]),'total_fit_weight':float(arrays[2].sum()),
                  'ridge':RIDGE,'tolerance':TOL,'gpu':torch.cuda.get_device_name(0),'arms':fits}
        fit_path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n'); del arrays
    fit_record = json.loads(fit_path.read_text())
    if (fit_record['seed'],fit_record['backbone_epoch'],fit_record['ridge'],fit_record['tolerance']) != (seed,epoch,RIDGE,TOL):
        raise ValueError('calibration parameters differ from the preregistration')
    raw = get_base_scores(data,model,'development',out,seed,epoch)
    del model; torch.cuda.empty_cache()
    with gzip.open(original/'development_pairs.json.gz','rt') as f:
        previous = json.load(f)['no_energy']
    checks = check_base_path(data,raw,previous); del previous
    evaluate(data,raw,fit_record['arms'],out,seed,checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',required=True,type=int)
    started=time.monotonic(); main(parser.parse_args().seed)
    print('elapsed_seconds',round(time.monotonic()-started,1),flush=True)
