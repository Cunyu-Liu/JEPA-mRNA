#!/usr/bin/env python3
"""Preregistered pair-type-stratified motif-energy calibration pilot."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from calibrate_frozen_family_scores import check_base_path, get_base_scores
from dp_decode_c_wrapper import nussinov_map_single
from evaluate_family_resnet_energy import paired_result
from family_motif_probe import valid_pair_mask
from train_family_resnet_energy import Data, EnergyHead, ROOT, TRIAL, scores


OUT = ROOT.parent / "stratified_energy_calibration_20261206"
RIDGE = 0.001
TOL = 1e-7
CHUNK = 65536
ARMS = ("no_energy", "global_aligned", "global_shuffled", "stratified_aligned", "stratified_shuffled")
CANONICAL = {"AU", "UA", "GC", "CG"}
WOBBLE = {"GU", "UG"}


def decoded_fast(row, i, j, values):
    length = len(row["seq"])
    matrix = np.full((length, length), -np.inf)
    matrix[i, j] = values
    return set(nussinov_map_single(matrix, valid_pair_mask(row["seq"])))


def pair_kind(sequence, i, j):
    kinds = []
    for left, right in zip(i, j):
        pair = sequence[int(left)] + sequence[int(right)]
        if pair in CANONICAL:
            kinds.append(0.0)
        elif pair in WOBBLE:
            kinds.append(1.0)
        else:
            raise ValueError(f"unsupported pair type: {pair}")
    return np.asarray(kinds, dtype=np.float64)


def calibration_arrays(data, base):
    rows = data.rows["early_stop"]
    sizes = Counter(row["family_id"] for row in rows)
    features, targets, weights, kinds = [], [], [], []
    for row in rows:
        i, j, y, within, aligned, shuffled = data.candidate(row)
        features.append(np.column_stack((base[row["sequence_id"]], aligned, shuffled)))
        targets.append(y)
        weights.append(within.astype(np.float64) / (len(sizes) * sizes[row["family_id"]]))
        kinds.append(pair_kind(row["seq"], i, j))
    return np.concatenate(features), np.concatenate(targets), np.concatenate(weights), np.concatenate(kinds)


def design(features, kinds, arm):
    one = torch.ones_like(features[:, :1])
    base = features[:, :1]
    if arm == "no_energy":
        return torch.cat((one, base), dim=1)
    energy = features[:, 1:3] if arm.endswith("aligned") else features[:, 3:5]
    if arm.startswith("global_"):
        return torch.cat((one, base, energy), dim=1)
    if arm.startswith("stratified_"):
        canonical = (1.0 - kinds)[:, None]
        wobble = kinds[:, None]
        return torch.cat((one, base, energy * canonical, energy * wobble), dim=1)
    raise ValueError(arm)


def parameter_width(arm):
    if arm == "no_energy":
        return 2
    if arm.startswith("global_"):
        return 4
    if arm.startswith("stratified_"):
        return 6
    raise ValueError(arm)


def fit(arrays, arm):
    features, targets, weights, kinds = arrays
    width = parameter_width(arm)
    center = torch.zeros(width, dtype=torch.float64, device="cuda")
    center[1] = 1.0
    theta = center.clone()
    eye = torch.eye(width, dtype=torch.float64, device="cuda")

    def objective(parameters, derivatives):
        difference = parameters - center
        loss = (RIDGE / 2) * difference.square().sum()
        gradient, hessian = RIDGE * difference, RIDGE * eye
        for start in range(0, len(targets), CHUNK):
            span = slice(start, start + CHUNK)
            x = design(
                torch.as_tensor(features[span], device="cuda", dtype=torch.float64),
                torch.as_tensor(kinds[span], device="cuda", dtype=torch.float64),
                arm,
            )
            y = torch.as_tensor(targets[span], device="cuda", dtype=torch.float64)
            w = torch.as_tensor(weights[span], device="cuda", dtype=torch.float64)
            logits = x @ parameters
            loss = loss + (w * F.binary_cross_entropy_with_logits(logits, y, reduction="none")).sum()
            if derivatives:
                probability = logits.sigmoid()
                gradient = gradient + x.T @ (w * (probability - y))
                curvature = w * probability * (-logits).sigmoid()
                hessian = hessian + x.T @ (curvature[:, None] * x)
        return float(loss), gradient, hessian

    history = []
    while True:
        value, gradient, hessian = objective(theta, True)
        norm = float(gradient.abs().max())
        history.append({"objective": value, "max_abs_gradient": norm})
        if not np.isfinite([value, norm]).all():
            raise RuntimeError("nonfinite calibration objective or gradient")
        if norm <= TOL:
            return {"coefficients": theta.tolist(), "history": history, "stop": "maximum_absolute_gradient"}
        step = torch.linalg.solve(hessian, gradient)
        scale = 1.0
        decrease = float(gradient @ step)
        while True:
            candidate = theta - scale * step
            if torch.equal(candidate, theta):
                raise RuntimeError("Newton solve stalled above the registered tolerance")
            trial, _, _ = objective(candidate, False)
            if trial <= value - 0.0001 * scale * decrease:
                theta = candidate
                break
            scale *= 0.5


def contrast(first, second, seed=20261206, draws=10000):
    common = sorted(set(first) & set(second))
    differences = np.asarray([first[name] - second[name] for name in common])
    rng = np.random.default_rng(seed)
    values = rng.choice(differences, (draws, len(differences)), replace=True).mean(axis=1)
    return {
        "n_families": len(common),
        "delta": float(differences.mean()),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


@torch.inference_mode()
def evaluate(data, raw, fits, output, seed, checks):
    coefficients = {
        arm: torch.tensor(fits[arm]["coefficients"], device="cuda", dtype=torch.float64)
        for arm in ARMS
    }
    predictions = {arm: {} for arm in ARMS}
    groups = {arm: defaultdict(list) for arm in ARMS}
    totals = {arm: np.zeros(3, dtype=np.int64) for arm in ARMS}
    recall_counts = {arm: defaultdict(lambda: defaultdict(lambda: np.zeros(2, dtype=np.int64))) for arm in ARMS}

    for index, row in enumerate(data.rows["development"], 1):
        i, j, _, _, aligned, shuffled = data.candidate(row)
        key = row["sequence_id"]
        x = torch.as_tensor(np.column_stack((raw[key], aligned, shuffled)), device="cuda", dtype=torch.float64)
        kinds = torch.as_tensor(pair_kind(row["seq"], i, j), device="cuda", dtype=torch.float64)
        truth = row["truth"]
        truth_canonical = {(a, b) for a, b in truth if row["seq"][a] + row["seq"][b] in CANONICAL}
        truth_wobble = {(a, b) for a, b in truth if row["seq"][a] + row["seq"][b] in WOBBLE}
        for arm in ARMS:
            values = (design(x, kinds, arm) @ coefficients[arm]).cpu().numpy()
            predicted = decoded_fast(row, i, j, values)
            tp = len(predicted & truth)
            fp, fn = len(predicted) - tp, len(truth) - tp
            f1 = 2 * tp / (2 * tp + fp + fn) if truth or predicted else 1.0
            predictions[arm][key] = {
                "family": row["family_id"], "pairs": sorted(predicted),
                "tp": tp, "fp": fp, "fn": fn, "f1": f1,
            }
            groups[arm][row["family_id"]].append(f1)
            totals[arm] += (tp, fp, fn)
            for label, subset in (("canonical", truth_canonical), ("wobble", truth_wobble)):
                recall_counts[arm][row["family_id"]][label][0] += len(predicted & subset)
                recall_counts[arm][row["family_id"]][label][1] += len(subset)
        if index % 1000 == 0:
            print(f"decoded development molecules {index}", flush=True)

    report = {
        "trial": "stratified_energy_calibration", "seed": seed, "arms": {},
        "base_path_readback": checks, "preregistration": "2026-12-06-stratified-energy-calibration-pilot.md",
    }
    family_recall = {arm: {label: {} for label in ("canonical", "wobble")} for arm in ARMS}
    for arm in ARMS:
        means = {family: float(np.mean(values)) for family, values in groups[arm].items()}
        tp, fp, fn = map(int, totals[arm])
        report["arms"][arm] = {
            "family_f1": means, "family_mean": float(np.mean(list(means.values()))),
            "n_families": len(means), "n_sequences": len(predictions[arm]),
            "tp": tp, "fp": fp, "fn": fn, "micro_f1": 2 * tp / (2 * tp + fp + fn),
        }
        for label in ("canonical", "wobble"):
            for family, labels in recall_counts[arm].items():
                hit, count = labels[label]
                if count:
                    family_recall[arm][label][family] = float(hit / count)

    aligned_means = report["arms"]["stratified_aligned"]["family_f1"]
    report["paired"] = {
        "stratified_aligned_minus_no_energy": paired_result(aligned_means, report["arms"]["no_energy"]["family_f1"]),
        "stratified_aligned_minus_global_aligned": paired_result(aligned_means, report["arms"]["global_aligned"]["family_f1"]),
        "stratified_aligned_minus_stratified_shuffled": paired_result(aligned_means, report["arms"]["stratified_shuffled"]["family_f1"]),
    }
    wobble_gain = {
        family: family_recall["stratified_aligned"]["wobble"][family] - family_recall["stratified_shuffled"]["wobble"][family]
        for family in family_recall["stratified_aligned"]["wobble"]
        if family in family_recall["stratified_shuffled"]["wobble"]
    }
    canonical_gain = {
        family: family_recall["stratified_aligned"]["canonical"][family] - family_recall["stratified_shuffled"]["canonical"][family]
        for family in family_recall["stratified_aligned"]["canonical"]
        if family in family_recall["stratified_shuffled"]["canonical"]
    }
    report["mechanism"] = {
        "wobble_minus_canonical_recall_gain": contrast(wobble_gain, canonical_gain),
        "family_recall": family_recall,
    }
    primary = report["paired"]
    report["primary_passed"] = all(
        primary[key]["delta_macro"] >= 0.02 and primary[key]["ci95"][0] > 0
        for key in ("stratified_aligned_minus_no_energy", "stratified_aligned_minus_stratified_shuffled")
    )
    report["mechanism_passed"] = (
        primary["stratified_aligned_minus_global_aligned"]["delta_macro"] >= 0.01
        and primary["stratified_aligned_minus_global_aligned"]["ci95"][0] > 0
        and report["mechanism"]["wobble_minus_canonical_recall_gain"]["delta"] > 0
        and report["mechanism"]["wobble_minus_canonical_recall_gain"]["ci95"][0] > 0
    )
    if report["primary_passed"] and report["mechanism_passed"]:
        report["verdict"] = "PASS_STRATIFIED_MECHANISM"
    elif report["primary_passed"]:
        report["verdict"] = "PASS_PRACTICAL_NON_SPECIFIC"
    else:
        report["verdict"] = "FAIL_STRATIFIED_MECHANISM"

    with gzip.open(output / "development_pairs.json.gz", "wt") as stream:
        json.dump(predictions, stream, separators=(",", ":"))
    (output / "development_gate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"verdict": report["verdict"], "paired": report["paired"], "mechanism": report["mechanism"]["wobble_minus_canonical_recall_gain"]}, indent=2), flush=True)


def main(seed):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.set_grad_enabled(False)
    original = ROOT / f"resnet_seed{seed}"
    convergence = json.loads((original / "convergence.json").read_text())
    if convergence["status"] != "all_arms_converged":
        raise ValueError("the supervised backbone has not converged")
    state = torch.load(original / "no_energy.pt", map_location="cpu", weights_only=False)
    epoch = convergence["best_epoch"]["no_energy"]
    if (state["trial"], state["seed"], state["arm"], state["epoch"]) != (TRIAL, seed, "no_energy", epoch):
        raise ValueError("wrong frozen no-energy checkpoint")
    output = OUT / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    data = Data(("early_stop", "development"))
    model = EnergyHead().cuda().eval()
    model.load_state_dict(state["state_dict"])
    del state
    print("frozen backbone", str(original / "no_energy.pt"), epoch, torch.cuda.get_device_name(0), flush=True)
    train = get_base_scores(data, model, "early_stop", output, seed, epoch)
    fit_path = output / "calibration_fit.json"
    if fit_path.exists():
        record = json.loads(fit_path.read_text())
        if (record["seed"], record["backbone_epoch"], record["ridge"], record["tolerance"]) != (seed, epoch, RIDGE, TOL):
            raise ValueError("existing calibration fit does not match the preregistration")
        fits = record["arms"]
        print("reused calibration fit", fit_path, flush=True)
    else:
        arrays = calibration_arrays(data, train)
        fits = {}
        for arm in ARMS:
            fits[arm] = fit(arrays, arm)
            print(arm, fits[arm]["coefficients"], fits[arm]["history"][-1], flush=True)
        record = {
            "seed": seed, "backbone_epoch": epoch,
            "base_checkpoint": str(original / "no_energy.pt"),
            "n_sequences": len(train), "n_families": len({row["family_id"] for row in data.rows["early_stop"]}),
            "n_pairs": len(arrays[1]), "total_fit_weight": float(arrays[2].sum()),
            "ridge": RIDGE, "tolerance": TOL, "gpu": torch.cuda.get_device_name(0), "arms": fits,
        }
        fit_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        del arrays
    raw = get_base_scores(data, model, "development", output, seed, epoch)
    del model
    torch.cuda.empty_cache()
    with gzip.open(original / "development_pairs.json.gz", "rt") as stream:
        previous = json.load(stream)["no_energy"]
    checks = check_base_path(data, raw, previous)
    del previous
    evaluate(data, raw, fits, output, seed, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    arguments = parser.parse_args()
    started = time.monotonic()
    main(arguments.seed)
    print("elapsed_seconds", round(time.monotonic() - started, 1), flush=True)
