#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from dp_decode_c_wrapper import nussinov_map_single
from family_full_embedding_turner_probe import OBJECTIVE_SCALE, PENALTY, TOL, arm_features, evaluate_full, objective
from rnajepa.harness import valid_pair_mask


DIM = 1280
WIDTH = 2 * DIM
BLOCK = 4096
ARMS = ("embedding", "aligned", "shuffled")
TYPES = ("AU", "UA", "GC", "CG", "GU", "UG")
EDGES = np.array([8, 16, 32, 64, 128])
SEED = 20261207


def load_embeddings(path):
    with np.load(path, allow_pickle=True) as data:
        offsets = data["offsets"]
        sequences = data["seqs"].tolist()
        values = data["h"]
        return {sequence: values[offsets[index]:offsets[index + 1]] for index, sequence in enumerate(sequences)}


def project(train, embeddings, eigenvalue_floor=1e-6):
    residues = torch.as_tensor(np.concatenate([embeddings[row["seq"]] for row in train]), dtype=torch.float64, device="cuda")
    mean = residues.mean(dim=0)
    residues -= mean
    covariance = residues.T @ residues / max(1, len(residues) - 1)
    eigenvalues, axes = torch.linalg.eigh(covariance)
    scale = eigenvalues.clamp_min(eigenvalue_floor).sqrt()
    transform = axes / scale
    projected = {}
    for sequence, array in embeddings.items():
        hidden = torch.as_tensor(array, dtype=torch.float64, device="cuda")
        projected[sequence] = ((hidden - mean) @ transform).float().cpu().numpy()
    return projected, mean.cpu().numpy(), transform.cpu().numpy(), eigenvalues.cpu().numpy()


def dms_vectors(row):
    values = np.asarray([np.nan if value is None else value for value in row["reactivity"]], dtype=np.float64)
    missing = ~np.isfinite(values)
    finite = values[np.isfinite(values)]
    median = float(np.median(finite)) if len(finite) else 0.0
    values = np.where(missing, median, values)
    return np.column_stack((values, missing.astype(np.float64)))


def pair_features(vectors, i, j):
    left, right = vectors[i], vectors[j]
    return np.column_stack((left[:, 0], right[:, 0], left[:, 0] * right[:, 0],
                            np.abs(left[:, 0] - right[:, 0]), left[:, 1], right[:, 1])).astype(np.float32)


def prepare(rows, embeddings, device="cuda"):
    items = []
    for row in rows:
        sequence = row["seq"]
        i, j = np.nonzero(np.triu(valid_pair_mask(sequence), k=1))
        oriented = np.fromiter((TYPES.index(sequence[a] + sequence[b]) for a, b in zip(i, j)), dtype=np.int64, count=len(i))
        group = 6 * oriented + np.searchsorted(EDGES, j - i, side="right")
        vectors = dms_vectors(row)
        aligned = pair_features(vectors, i, j)
        rng = np.random.default_rng(SEED + sum(ord(char) for char in row["name"]))
        shuffled_vectors = vectors[rng.permutation(len(vectors))]
        shuffled = pair_features(shuffled_vectors, i, j)
        truth = {tuple(pair) for pair in row["pairs"]}
        observed = np.fromiter(((int(a), int(b)) in truth for a, b in zip(i, j)), dtype=np.bool_, count=len(i))
        items.append({
            "group": torch.as_tensor(group, dtype=torch.long, device=device),
            "observed": torch.as_tensor(observed, dtype=torch.float64, device=device),
            "i": torch.as_tensor(i, dtype=torch.long, device=device),
            "j": torch.as_tensor(j, dtype=torch.long, device=device),
            "aligned": torch.as_tensor(aligned, dtype=torch.float64, device=device),
            "shuffled": torch.as_tensor(shuffled, dtype=torch.float64, device=device),
            "h": torch.as_tensor(embeddings[sequence], dtype=torch.float32),
        })
    return items


def fit_arm(items, arm):
    device = items[0]["group"].device
    total_pos, total_neg = 0, 0
    for item in items:
        total_pos += int(item["observed"].sum().item())
        total_neg += int(item["observed"].numel() - item["observed"].sum().item())
    for item in items:
        y = item["observed"]
        item["weight"] = torch.where(y.bool(), 0.5 / max(1, total_pos), 0.5 / max(1, total_neg)).double()
    width = WIDTH + (0 if arm == "embedding" else items[0]["aligned"].shape[1])
    parameters = torch.zeros(36 + width, dtype=torch.float64, device=device)
    solver = torch.optim.LBFGS([parameters], lr=1, max_iter=100, history_size=100,
                               tolerance_grad=TOL / 100, tolerance_change=0.0,
                               line_search_fn="strong_wolfe")
    history = []

    def closure():
        loss, gradient = objective(parameters, items, arm, BLOCK)
        parameters.grad = gradient * OBJECTIVE_SCALE
        return loss * OBJECTIVE_SCALE

    while True:
        loss, gradient = objective(parameters, items, arm, BLOCK)
        norm = float(gradient.abs().max())
        history.append({"loss": float(loss), "gradient_max_abs": norm})
        if not np.isfinite([float(loss), norm]).all():
            raise RuntimeError("nonfinite DMS calibration objective")
        if norm < TOL:
            break
        solver.step(closure)
    return parameters.detach(), {"history": history, "n_positive": total_pos, "n_negative": total_neg,
                                  "stop_reason": "full_objective_gradient_below_tolerance"}


def pooled(records):
    tp = sum(record["tp"] for record in records)
    fp = sum(record["fp"] for record in records)
    fn = sum(record["fn"] for record in records)
    return {"tp": tp, "fp": fp, "fn": fn,
            "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "macro_f1": float(np.mean([record["f1"] for record in records]))}


def paired(first, second, draws=10000):
    delta = np.asarray([first[name]["f1"] - second[name]["f1"] for name in sorted(first)])
    rng = np.random.default_rng(SEED)
    values = rng.choice(delta, (draws, len(delta)), replace=True).mean(axis=1)
    return {"n_clusters": len(delta), "delta_macro": float(delta.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    rows = [json.loads(line) for line in args.labels.read_text().splitlines() if line]
    for row in rows:
        row["length"] = len(row["seq"])
        row["family_id"] = row["name"]
        row["sequence_id"] = row["name"]
        row["truth"] = {tuple(pair) for pair in row["pairs"]}
    embeddings = load_embeddings(args.embeddings)
    folds = {}
    for held_out in rows:
        train = [row for row in rows if row["name"] != held_out["name"]]
        projected, mean, transform, eigenvalues = project(train, embeddings)
        train_items = prepare(train, projected)
        test_items = prepare([held_out], projected)
        fold = {"held_out": held_out["name"], "arms": {}}
        for arm in ARMS:
            parameters, fit = fit_arm(train_items, arm)
            evaluation = evaluate_full(parameters, [held_out], test_items, arm, BLOCK)
            record = next(iter(evaluation["per_family"].values()))
            fold["arms"][arm] = {"fit": fit, "evaluation": evaluation, "record": record}
        folds[held_out["name"]] = fold
        print(json.dumps({"held_out": held_out["name"], "f1": {arm: fold["arms"][arm]["record"]["f1"] for arm in ARMS}}), flush=True)
    per_arm = {arm: {name: fold["arms"][arm]["record"] for name, fold in folds.items()} for arm in ARMS}
    pooled_metrics = {arm: pooled(list(per_arm[arm].values())) for arm in ARMS}
    effects = {
        "aligned_minus_embedding": paired(per_arm["aligned"], per_arm["embedding"]),
        "aligned_minus_shuffled": paired(per_arm["aligned"], per_arm["shuffled"]),
    }
    passed = all(effect["delta_macro"] >= 0.02 and effect["ci95"][0] > 0 for effect in effects.values())
    result = {"trial": "dms_reactivity_leave_one_cluster_out", "seed": SEED,
              "n_clusters": len(rows), "folds": folds, "pooled": pooled_metrics,
              "effects": effects, "passed": passed,
              "verdict": "PASS_DMS_MECHANISM" if passed else "FAIL_OR_INCONCLUSIVE_DMS_MECHANISM"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"verdict": result["verdict"], "pooled": pooled_metrics, "effects": effects}, indent=2))


if __name__ == "__main__":
    main()
