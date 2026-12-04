#!/usr/bin/env python3
"""Fit capacity-aware residual gates on frozen supervised RNA pair scores."""
import argparse
from collections import defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from calibrate_frozen_family_scores import (
    RIDGE,
    TOL,
    check_base_path,
    decoded,
    design,
    fit as fit_linear,
    get_base_scores,
)
from evaluate_family_resnet_energy import paired_result
from train_family_resnet_energy import ROOT, TRIAL, Data, EnergyHead, scores


OUT = ROOT.parent / "gated_family_scores_20261204"
ARMS = ("no_energy", "additive_aligned", "additive_shuffled", "gated_aligned", "gated_shuffled")
GATED = ("gated_aligned", "gated_shuffled")


def gated_logits(base, aligned, shuffled, arm, params):
    energy = aligned if arm == "gated_aligned" else shuffled
    uncertainty = 1.0 - 2.0 * (base.sigmoid() - 0.5).abs()
    motif = torch.log1p(energy.abs().sum(dim=1))
    gate = torch.sigmoid(params[0] - params[1] * uncertainty + params[2] * motif)
    residual = energy @ params[3:5]
    return base + gate * residual


def fit_gated(base, aligned, shuffled, target, weight, arm):
    center = torch.zeros(5, dtype=torch.float64, device="cuda")
    params = center.clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [params],
        lr=1.0,
        max_iter=100,
        history_size=100,
        tolerance_grad=TOL,
        tolerance_change=0.0,
        line_search_fn="strong_wolfe",
    )
    energy = aligned if arm == "gated_aligned" else shuffled
    history = []

    def closure():
        optimizer.zero_grad(set_to_none=True)
        diff = params - center
        loss = (RIDGE / 2.0) * diff.square().sum()
        logits = gated_logits(base, aligned, shuffled, arm, params)
        loss = loss + (weight * F.binary_cross_entropy_with_logits(logits, target, reduction="none")).sum()
        loss.backward()
        return loss

    while True:
        loss = float(closure().item())
        gradient = float(params.grad.abs().max().item())
        history.append({"objective": loss, "max_abs_gradient": gradient})
        if not np.isfinite([loss, gradient]).all():
            raise RuntimeError(f"nonfinite gated objective: {arm}")
        if gradient <= TOL:
            return {"coefficients": params.detach().cpu().tolist(), "history": history,
                    "stop": "maximum_absolute_gradient"}
        optimizer.step(closure)


def calibration_arrays(data, base):
    rows = data.rows["early_stop"]
    sizes = defaultdict(int)
    for row in rows:
        sizes[row["family_id"]] += 1
    bases, aligned, shuffled, targets, weights = [], [], [], [], []
    for row in rows:
        _, _, y, within, a, s = data.candidate(row)
        bases.append(base[row["sequence_id"]])
        aligned.append(a)
        shuffled.append(s)
        targets.append(y)
        weights.append(within.astype(np.float64) / (len(sizes) * sizes[row["family_id"]]))
    return tuple(torch.as_tensor(np.concatenate(values), device="cuda", dtype=torch.float64)
                 for values in (bases, aligned, shuffled, targets, weights))


def fit_all(data, base):
    arrays = calibration_arrays(data, base)
    features = torch.cat((arrays[0][:, None], arrays[1], arrays[2]), dim=1)
    linear_arrays = (features.cpu().numpy(), arrays[3].cpu().numpy(), arrays[4].cpu().numpy())
    fits = {
        "no_energy": fit_linear(linear_arrays, "no_energy"),
        "additive_aligned": fit_linear(linear_arrays, "aligned"),
        "additive_shuffled": fit_linear(linear_arrays, "shuffled"),
    }
    for arm in GATED:
        fits[arm] = fit_gated(*arrays, arm)
    return fits


def evaluate(data, raw, fits, out, seed, checks):
    coefs = {arm: torch.tensor(fits[arm]["coefficients"], device="cuda", dtype=torch.float64) for arm in ARMS}
    predictions = {arm: {} for arm in ARMS}
    groups = {arm: defaultdict(list) for arm in ARMS}
    totals = {arm: np.zeros(3, dtype=np.int64) for arm in ARMS}
    for index, row in enumerate(data.rows["development"], 1):
        i, j, _, _, aligned, shuffled = data.candidate(row)
        key = row["sequence_id"]
        base = torch.as_tensor(raw[key], device="cuda", dtype=torch.float64)
        a = torch.as_tensor(aligned, device="cuda", dtype=torch.float64)
        s = torch.as_tensor(shuffled, device="cuda", dtype=torch.float64)
        for arm in ARMS:
            if arm in GATED:
                values = gated_logits(base, a, s, arm, coefs[arm]).cpu().numpy()
            else:
                x = torch.cat((base[:, None], a, s), dim=1)
                linear_arm = "no_energy" if arm == "no_energy" else ("aligned" if arm == "additive_aligned" else "shuffled")
                values = (design(x, linear_arm) @ coefs[arm]).cpu().numpy()
            predicted = decoded(row, i, j, values)
            truth = row["truth"]
            tp = len(predicted & truth)
            fp, fn = len(predicted) - tp, len(truth) - tp
            f1 = 2 * tp / (2 * tp + fp + fn) if truth or predicted else 1.0
            predictions[arm][key] = {"family": row["family_id"], "pairs": sorted(predicted),
                                     "tp": tp, "fp": fp, "fn": fn, "f1": f1}
            groups[arm][row["family_id"]].append(f1)
            totals[arm] += (tp, fp, fn)
        if index % 1000 == 0:
            print("decoded development molecules", index, flush=True)

    report = {"trial": "capacity_aware_residual_gating", "seed": seed, "arms": {},
              "base_path_readback": checks}
    for arm in ARMS:
        means = {family: float(np.mean(values)) for family, values in groups[arm].items()}
        tp, fp, fn = map(int, totals[arm])
        report["arms"][arm] = {"family_f1": means, "family_mean": float(np.mean(list(means.values()))),
                               "n_families": len(means), "n_sequences": len(predictions[arm]),
                               "tp": tp, "fp": fp, "fn": fn,
                               "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    aligned = report["arms"]["gated_aligned"]["family_f1"]
    report["paired"] = {
        "no_energy": paired_result(aligned, report["arms"]["no_energy"]["family_f1"]),
        "gated_shuffled": paired_result(aligned, report["arms"]["gated_shuffled"]["family_f1"]),
        "additive_aligned": paired_result(aligned, report["arms"]["additive_aligned"]["family_f1"]),
    }
    report["passed"] = all(report["paired"][key]["delta_macro"] >= 0.02 and
                           report["paired"][key]["ci95"][0] > 0
                           for key in ("no_energy", "gated_shuffled"))
    with gzip.open(out / "development_pairs.json.gz", "wt") as handle:
        json.dump(predictions, handle, separators=(",", ":"))
    (out / "development_gate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("gated gate", report["passed"], report["paired"], flush=True)


def main(seed):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    original = ROOT / f"resnet_seed{seed}"
    convergence = json.loads((original / "convergence.json").read_text())
    if convergence["status"] != "all_arms_converged":
        raise ValueError("the supervised backbone has not converged")
    state = torch.load(original / "no_energy.pt", map_location="cpu", weights_only=False)
    epoch = convergence["best_epoch"]["no_energy"]
    if (state["trial"], state["seed"], state["arm"], state["epoch"]) != (TRIAL, seed, "no_energy", epoch):
        raise ValueError("wrong frozen no-energy checkpoint")
    out = OUT / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    data = Data(("early_stop", "development"))
    model = EnergyHead().cuda().eval()
    model.load_state_dict(state["state_dict"])
    del state
    train = get_base_scores(data, model, "early_stop", out, seed, epoch)
    fit_path = out / "calibration_fit.json"
    if not fit_path.exists():
        fits = fit_all(data, train)
        record = {"seed": seed, "backbone_epoch": epoch, "base_checkpoint": str(original / "no_energy.pt"),
                  "n_sequences": len(train), "n_families": len({r["family_id"] for r in data.rows["early_stop"]}),
                  "ridge": RIDGE, "tolerance": TOL, "gpu": torch.cuda.get_device_name(0), "arms": fits}
        fit_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    fit_record = json.loads(fit_path.read_text())
    if (fit_record["seed"], fit_record["backbone_epoch"], fit_record["ridge"], fit_record["tolerance"]) != (seed, epoch, RIDGE, TOL):
        raise ValueError("calibration parameters differ from the preregistration")
    raw = get_base_scores(data, model, "development", out, seed, epoch)
    del model
    torch.cuda.empty_cache()
    with gzip.open(original / "development_pairs.json.gz", "rt") as handle:
        previous = json.load(handle)["no_energy"]
    checks = check_base_path(data, raw, previous)
    del previous
    evaluate(data, raw, fit_record["arms"], out, seed, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    started = time.monotonic()
    main(parser.parse_args().seed)
    print("elapsed_seconds", round(time.monotonic() - started, 1), flush=True)
