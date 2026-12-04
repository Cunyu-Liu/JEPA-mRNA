#!/usr/bin/env python3
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


ARMS = ("no_energy", "additive_aligned", "additive_shuffled", "gated_aligned", "gated_shuffled")


def paired(candidate, control):
    keys = sorted(candidate)
    diff = np.array([candidate[k] - control[k] for k in keys])
    rng = np.random.default_rng(20261206)
    draws = rng.choice(diff, (10000, len(diff)), replace=True).mean(axis=1)
    return {"n_families": len(diff), "delta_macro": float(diff.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run / "development_gate.json").read_text())
    with gzip.open(args.run / "development_pairs.json.gz", "rt") as stream:
        predictions = json.load(stream)
    truth = {}
    with args.data.open() as stream:
        for line in stream:
            row = json.loads(line)
            truth[row["sequence_id"]] = ({tuple(p) for p in row["pairs"]}, row["family_id"], len(row["seq"]))

    errors = []
    summary = {}
    family_means = {}
    for arm in ARMS:
        if set(predictions[arm]) != set(truth):
            errors.append(f"{arm}: prediction ids differ from development data")
            continue
        groups = defaultdict(list)
        totals = np.zeros(3, dtype=np.int64)
        for ident, record in predictions[arm].items():
            target, family, length = truth[ident]
            predicted = {tuple(p) for p in record["pairs"]}
            if len(predicted) != len(record["pairs"]):
                errors.append(f"{arm}/{ident}: duplicate predicted pairs")
            if any(not 0 <= i < j < length for i, j in predicted):
                errors.append(f"{arm}/{ident}: predicted endpoint out of range")
            tp = len(predicted & target)
            fp = len(predicted - target)
            fn = len(target - predicted)
            f1 = 2 * tp / (2 * tp + fp + fn) if predicted or target else 1.0
            if (record["family"], record["tp"], record["fp"], record["fn"]) != (family, tp, fp, fn):
                errors.append(f"{arm}/{ident}: stored counts or family differ")
            if abs(record["f1"] - f1) > 1e-12:
                errors.append(f"{arm}/{ident}: stored F1 differs")
            groups[family].append(f1)
            totals += (tp, fp, fn)
        means = {family: float(np.mean(values)) for family, values in groups.items()}
        family_means[arm] = means
        tp, fp, fn = map(int, totals)
        micro = 2 * tp / max(1, 2 * tp + fp + fn)
        stored = report["arms"][arm]
        if abs(stored["family_mean"] - float(np.mean(list(means.values())))) > 1e-12:
            errors.append(f"{arm}: family_mean differs")
        if abs(stored["micro_f1"] - micro) > 1e-12:
            errors.append(f"{arm}: micro_f1 differs")
        summary[arm] = {"family_mean": float(np.mean(list(means.values()))), "micro_f1": micro,
                        "tp": tp, "fp": fp, "fn": fn}

    recomputed = {
        "no_energy": paired(family_means["gated_aligned"], family_means["no_energy"]),
        "gated_shuffled": paired(family_means["gated_aligned"], family_means["gated_shuffled"]),
        "additive_aligned": paired(family_means["gated_aligned"], family_means["additive_aligned"]),
    }
    for key, value in recomputed.items():
        stored = report["paired"][key]
        if abs(stored["delta_macro"] - value["delta_macro"]) > 1e-12:
            errors.append(f"paired/{key}: delta differs")
        if not np.allclose(stored["ci95"], value["ci95"], rtol=0, atol=1e-12):
            errors.append(f"paired/{key}: CI differs")
    passed = all(recomputed[key]["delta_macro"] >= 0.02 and recomputed[key]["ci95"][0] > 0
                 for key in ("no_energy", "gated_shuffled"))
    if passed != bool(report["passed"]):
        errors.append("top-level passed differs")
    print(json.dumps({"verified": not errors, "passed": passed, "arms": summary,
                      "paired": recomputed, "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
