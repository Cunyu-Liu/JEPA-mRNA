#!/usr/bin/env python3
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
from train_family_resnet_energy import ROOT, Data


ARMS = ("no_residual", "residual_aligned", "residual_shuffled")
RIDGE = 0.001
TOL = 1e-7
CHUNK = 65536


def load_scores(path, single=False):
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"].tolist()
        if single:
            offsets, values = data["offsets"], data["values"]
            return {ident: values[offsets[i]:offsets[i + 1]] for i, ident in enumerate(ids)}
        output = {}
        for arm in ("embedding", "aligned", "shuffled"):
            offsets, values = data[arm + "_offsets"], data[arm + "_values"]
            output[arm] = {ident: values[offsets[i]:offsets[i + 1]] for i, ident in enumerate(ids)}
        return output


def arrays(data, deep, full):
    rows = data.rows["early_stop"]
    sizes = Counter(row["family_id"] for row in rows)
    base, residual_a, residual_s, target, weight = [], [], [], [], []
    for row in rows:
        ident = row["sequence_id"]
        _, _, y, within, _, _ = data.candidate(row)
        d = deep[ident]
        fa, fs, fe = full["aligned"][ident], full["shuffled"][ident], full["embedding"][ident]
        if not (len(d) == len(fa) == len(fs) == len(fe) == len(y)):
            raise ValueError("candidate length mismatch for " + ident)
        base.append(d)
        residual_a.append(fa - fe)
        residual_s.append(fs - fe)
        target.append(y)
        weight.append(within.astype(np.float64) / (len(sizes) * sizes[row["family_id"]]))
    return tuple(np.concatenate(values) for values in (base, residual_a, residual_s, target, weight))


def design(features, arm):
    one = np.ones((len(features[0]), 1), dtype=np.float64)
    if arm == "no_residual":
        return np.concatenate((one, features[0][:, None]), axis=1)
    residual = features[1] if arm == "residual_aligned" else features[2]
    return np.concatenate((one, features[0][:, None], residual[:, None]), axis=1)


def fit(features, arm):
    x = design(features, arm)
    width = x.shape[1]
    center = torch.zeros(width, dtype=torch.float64, device="cuda")
    center[1] = 1.0
    theta = center.clone()
    eye = torch.eye(width, dtype=torch.float64, device="cuda")
    target = torch.as_tensor(features[3], device="cuda", dtype=torch.float64)
    weight = torch.as_tensor(features[4], device="cuda", dtype=torch.float64)

    def objective(p, derivatives):
        diff = p - center
        loss = (RIDGE / 2.0) * diff.square().sum()
        grad, hessian = RIDGE * diff, RIDGE * eye
        for lo in range(0, len(target), CHUNK):
            span = slice(lo, lo + CHUNK)
            xb = torch.as_tensor(x[span], device="cuda", dtype=torch.float64)
            y, w = target[span], weight[span]
            z = xb @ p
            loss += (w * F.binary_cross_entropy_with_logits(z, y, reduction="none")).sum()
            if derivatives:
                prob = z.sigmoid()
                grad += xb.T @ (w * (prob - y))
                curvature = w * prob * (-z).sigmoid()
                hessian += xb.T @ (curvature[:, None] * xb)
        return float(loss), grad, hessian

    history = []
    while True:
        value, gradient, hessian = objective(theta, True)
        norm = float(gradient.abs().max())
        history.append({"objective": value, "max_abs_gradient": norm})
        if norm <= TOL:
            return {"coefficients": theta.tolist(), "history": history,
                    "stop": "maximum_absolute_gradient"}
        step = torch.linalg.solve(hessian, gradient)
        scale = 1.0
        decrease = float(gradient @ step)
        while True:
            candidate = theta - scale * step
            trial, _, _ = objective(candidate, False)
            if trial <= value - 0.0001 * scale * decrease:
                theta = candidate
                break
            scale *= 0.5


def decoded(row, i, j, values):
    n = len(row["seq"])
    matrix = np.full((n, n), -np.inf)
    matrix[i, j] = values
    return set(nussinov_map(matrix, valid_pair_mask(row["seq"])))


def evaluate(data, deep, full, fits, out):
    predictions = {arm: {} for arm in ARMS}
    groups = {arm: defaultdict(list) for arm in ARMS}
    totals = {arm: np.zeros(3, dtype=np.int64) for arm in ARMS}
    for index, row in enumerate(data.rows["development"], 1):
        ident = row["sequence_id"]
        i, j, _, _, _, _ = data.candidate(row)
        d = deep[ident]
        fe = full["embedding"][ident]
        features = (d, full["aligned"][ident] - fe, full["shuffled"][ident] - fe, None, None)
        for arm in ARMS:
            coef = torch.as_tensor(fits[arm]["coefficients"], device="cuda", dtype=torch.float64)
            x = torch.as_tensor(design(features, arm), device="cuda", dtype=torch.float64)
            values = (x @ coef).cpu().numpy()
            predicted = decoded(row, i, j, values)
            truth = row["truth"]
            tp = len(predicted & truth)
            fp, fn = len(predicted) - tp, len(truth) - tp
            f1 = 2 * tp / (2 * tp + fp + fn) if predicted or truth else 1.0
            predictions[arm][ident] = {"family": row["family_id"], "pairs": sorted(predicted),
                                       "tp": tp, "fp": fp, "fn": fn, "f1": f1}
            groups[arm][row["family_id"]].append(f1)
            totals[arm] += (tp, fp, fn)
        if index % 1000 == 0:
            print("decoded", index, flush=True)
    report = {"trial": "full_readout_residual_stack", "arms": {}}
    for arm in ARMS:
        means = {family: float(np.mean(values)) for family, values in groups[arm].items()}
        tp, fp, fn = map(int, totals[arm])
        report["arms"][arm] = {"family_f1": means, "family_mean": float(np.mean(list(means.values()))),
                               "n_families": len(means), "n_sequences": len(predictions[arm]),
                               "tp": tp, "fp": fp, "fn": fn,
                               "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    candidate = report["arms"]["residual_aligned"]["family_f1"]
    report["paired"] = {
        "no_residual": paired_result(candidate, report["arms"]["no_residual"]["family_f1"]),
        "residual_shuffled": paired_result(candidate, report["arms"]["residual_shuffled"]["family_f1"]),
    }
    report["passed"] = all(value["delta_macro"] >= 0.02 and value["ci95"][0] > 0
                           for value in report["paired"].values())
    with gzip.open(out / "development_pairs.json.gz", "wt") as stream:
        json.dump(predictions, stream, separators=(",", ":"))
    (out / "development_gate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "paired": report["paired"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep-dir", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    data = Data(("early_stop", "development"))
    deep_train = load_scores(args.deep_dir / "early_stop_base_logits.npz", single=True)
    deep_dev = load_scores(args.deep_dir / "development_base_logits.npz", single=True)
    full_train = load_scores(args.full_dir / "early_stop_full_readout.npz")
    full_dev = load_scores(args.full_dir / "development_full_readout.npz")
    fit_arrays = arrays(data, deep_train, full_train)
    fits = {arm: fit(fit_arrays, arm) for arm in ARMS}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration_fit.json").write_text(json.dumps({"arms": fits}, indent=2, allow_nan=False) + "\n")
    evaluate(data, deep_dev, full_dev, fits, args.out)
    print("elapsed_seconds", time.monotonic() - started, flush=True)


if __name__ == "__main__":
    main()
