#!/usr/bin/env python3
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


METHODS = ("full_readout_embedding", "full_readout_aligned", "full_readout_shuffled")


def paired(candidate, control):
    keys = sorted(candidate)
    diff = np.array([candidate[key] - control[key] for key in keys])
    rng = np.random.default_rng(20261206)
    draws = rng.choice(diff, (10000, len(diff)), replace=True).mean(axis=1)
    return {"n_families": len(diff), "delta_macro": float(diff.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    with args.reference.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    predictions = {}
    for method in METHODS:
        with gzip.open(args.predictions / (method + ".json.gz"), "rt") as stream:
            predictions[method] = json.load(stream)["pairs"]
    with gzip.open(args.result, "rt") as stream:
        stored = json.load(stream)
    errors = []
    summary = {}
    for reference_key in [key for key in ("pairs", "raw_chemical_pairs") if key in rows[0]]:
        group_values = {method: defaultdict(list) for method in METHODS}
        totals = {method: np.zeros(3, dtype=np.int64) for method in METHODS}
        for row in rows:
            truth = {tuple(pair) for pair in row[reference_key]}
            for method in METHODS:
                predicted = {tuple(pair) for pair in predictions[method][row["name"]]}
                tp = len(predicted & truth)
                fp = len(predicted - truth)
                fn = len(truth - predicted)
                f1 = 2 * tp / (2 * tp + fp + fn) if predicted or truth else 1.0
                group_values[method][row["group"]].append(f1)
                totals[method] += (tp, fp, fn)
        means = {method: {group: float(np.mean(values)) for group, values in groups.items()}
                 for method, groups in group_values.items()}
        recomputed = {
            control: paired(means["full_readout_aligned"], means[control])
            for control in ("full_readout_embedding", "full_readout_shuffled")
        }
        for control, value in recomputed.items():
            saved = stored["paired"][reference_key][control]
            if abs(value["delta_macro"] - saved["delta_macro"]) > 1e-12:
                errors.append(f"{reference_key}/{control}: delta differs")
            if not np.allclose(value["ci95"], saved["ci95"], rtol=0, atol=1e-12):
                errors.append(f"{reference_key}/{control}: CI differs")
        summary[reference_key] = {"paired": recomputed,
                                  "methods": {method: float(np.mean(list(values.values())))
                                              for method, values in means.items()}}
    print(json.dumps({"verified": not errors, "summary": summary, "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
