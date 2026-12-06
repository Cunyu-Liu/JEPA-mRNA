#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


ARMS = ("no_energy", "global_aligned", "global_shuffled", "stratified_aligned", "stratified_shuffled")
CANONICAL = {"AU", "UA", "GC", "CG"}
WOBBLE = {"GU", "UG"}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_predictions(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def paired(first, second, seed=20261206, draws=10000):
    common = sorted(set(first) & set(second))
    delta = np.asarray([first[name] - second[name] for name in common])
    rng = np.random.default_rng(seed)
    values = rng.choice(delta, (draws, len(delta)), replace=True).mean(axis=1)
    return {
        "n_families": len(common),
        "delta_macro": float(delta.mean()),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def contrast(first, second, seed=20261206, draws=10000):
    common = sorted(set(first) & set(second))
    delta = np.asarray([first[name] - second[name] for name in common])
    rng = np.random.default_rng(seed)
    values = rng.choice(delta, (draws, len(delta)), replace=True).mean(axis=1)
    return {
        "n_families": len(common),
        "delta": float(delta.mean()),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = load_jsonl(args.data)
    predictions = load_predictions(args.pairs)
    gate = load_json(args.gate)
    recomputed = {}
    recall = {arm: {label: {} for label in ("canonical", "wobble")} for arm in ARMS}

    for arm in ARMS:
        family_values = {}
        family_counts = {}
        totals = np.zeros(3, dtype=np.int64)
        for row in rows:
            name = row["sequence_id"]
            truth = {tuple(pair) for pair in row["pairs"]}
            predicted = {tuple(pair) for pair in predictions[arm][name]["pairs"]}
            tp = len(truth & predicted)
            fp = len(predicted - truth)
            fn = len(truth - predicted)
            f1 = 2 * tp / (2 * tp + fp + fn) if truth or predicted else 1.0
            family_values.setdefault(row["family_id"], []).append(f1)
            totals += (tp, fp, fn)
            counts = family_counts.setdefault(row["family_id"], {label: np.zeros(2, dtype=np.int64) for label in ("canonical", "wobble")})
            for label, allowed in (("canonical", CANONICAL), ("wobble", WOBBLE)):
                subset = {(i, j) for i, j in truth if row["seq"][i] + row["seq"][j] in allowed}
                counts[label][0] += len(predicted & subset)
                counts[label][1] += len(subset)
        means = {family: float(np.mean(values)) for family, values in family_values.items()}
        tp, fp, fn = map(int, totals)
        recomputed[arm] = {
            "family_f1": means,
            "family_mean": float(np.mean(list(means.values()))),
            "n_families": len(means),
            "n_sequences": len(rows),
            "tp": tp, "fp": fp, "fn": fn,
            "micro_f1": 2 * tp / (2 * tp + fp + fn),
        }
        for label in ("canonical", "wobble"):
            for family, counts in family_counts.items():
                hit, count = counts[label]
                if count:
                    recall[arm][label][family] = float(hit / count)

    differences = {}
    for arm in ARMS:
        for key in ("family_mean", "n_families", "n_sequences", "tp", "fp", "fn", "micro_f1"):
            differences[f"{arm}.{key}"] = abs(recomputed[arm][key] - gate["arms"][arm][key])
    max_difference = max(differences.values())

    aligned = recomputed["stratified_aligned"]["family_f1"]
    paired_recomputed = {
        "stratified_aligned_minus_no_energy": paired(aligned, recomputed["no_energy"]["family_f1"]),
        "stratified_aligned_minus_global_aligned": paired(aligned, recomputed["global_aligned"]["family_f1"]),
        "stratified_aligned_minus_stratified_shuffled": paired(aligned, recomputed["stratified_shuffled"]["family_f1"]),
    }
    paired_difference = max(
        abs(paired_recomputed[key]["delta_macro"] - gate["paired"][key]["delta_macro"])
        for key in paired_recomputed
    )

    wobble_gain = {
        family: recall["stratified_aligned"]["wobble"][family] - recall["stratified_shuffled"]["wobble"][family]
        for family in recall["stratified_aligned"]["wobble"]
        if family in recall["stratified_shuffled"]["wobble"]
    }
    canonical_gain = {
        family: recall["stratified_aligned"]["canonical"][family] - recall["stratified_shuffled"]["canonical"][family]
        for family in recall["stratified_aligned"]["canonical"]
        if family in recall["stratified_shuffled"]["canonical"]
    }
    mechanism = contrast(wobble_gain, canonical_gain)
    mechanism_difference = abs(mechanism["delta"] - gate["mechanism"]["wobble_minus_canonical_recall_gain"]["delta"])

    verified = max_difference <= 1e-12 and paired_difference <= 1e-12 and mechanism_difference <= 1e-12
    result = {
        "verified": verified,
        "max_abs_arm_difference": max_difference,
        "max_abs_paired_difference": paired_difference,
        "max_abs_mechanism_difference": mechanism_difference,
        "paired": paired_recomputed,
        "mechanism": mechanism,
        "gate_verdict": gate["verdict"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not verified:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
