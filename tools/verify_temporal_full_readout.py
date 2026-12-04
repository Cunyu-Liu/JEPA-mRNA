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
    parser.add_argument("--panel", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads((args.panel / "panel_lock.json").read_text())
    prediction_dir = args.panel / "frozen_predictions"
    predictions = {}
    for method in METHODS:
        with gzip.open(prediction_dir / (method + ".json.gz"), "rt") as stream:
            predictions[method] = json.load(stream)["pairs"]
    with gzip.open(args.panel / "external_results_full_readout.json.gz", "rt") as stream:
        stored = json.load(stream)
    errors = []
    summary = {}
    for panel_name, spec in lock["panels"].items():
        with Path(spec["reference"]).open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        summary[panel_name] = {}
        for reference_key in ("pairs", "raw_chemical_pairs"):
            group_values = {method: defaultdict(list) for method in METHODS}
            totals = {method: np.zeros(3, dtype=np.int64) for method in METHODS}
            for row in rows:
                observed = set(row["observed"])
                truth = {tuple(pair) for pair in row[reference_key]}
                for method in METHODS:
                    raw = predictions[method][row["name"]]
                    predicted = {tuple(pair) for pair in raw}
                    if len(predicted) != len(raw):
                        errors.append(f"{panel_name}/{reference_key}/{method}/{row['name']}: duplicate pairs")
                    if any(not 0 <= i < j < row["length"] for i, j in predicted):
                        errors.append(f"{panel_name}/{reference_key}/{method}/{row['name']}: invalid endpoints")
                    predicted = {(i, j) for i, j in predicted if i in observed and j in observed}
                    tp = len(predicted & truth)
                    fp = len(predicted - truth)
                    fn = len(truth - predicted)
                    f1 = 2 * tp / (2 * tp + fp + fn) if predicted or truth else 1.0
                    group_values[method][row["group"]].append(f1)
                    totals[method] += (tp, fp, fn)
            group_means = {method: {group: float(np.mean(values)) for group, values in groups.items()}
                           for method, groups in group_values.items()}
            paired_results = {
                "full_readout_embedding": paired(group_means["full_readout_aligned"], group_means["full_readout_embedding"]),
                "full_readout_shuffled": paired(group_means["full_readout_aligned"], group_means["full_readout_shuffled"]),
            }
            passed = all(value["delta_macro"] >= 0.02 and value["ci95"][0] > 0
                         for value in paired_results.values())
            saved = stored["panels"][panel_name][reference_key]
            if passed != bool(saved["paired"]["passed"]):
                errors.append(f"{panel_name}/{reference_key}: passed differs")
            for control, value in paired_results.items():
                if abs(value["delta_macro"] - saved["paired"][control]["delta_macro"]) > 1e-12:
                    errors.append(f"{panel_name}/{reference_key}/{control}: delta differs")
                if not np.allclose(value["ci95"], saved["paired"][control]["ci95"], rtol=0, atol=1e-12):
                    errors.append(f"{panel_name}/{reference_key}/{control}: CI differs")
            metrics = {}
            for method in METHODS:
                tp, fp, fn = map(int, totals[method])
                metrics[method] = {"group_mean": float(np.mean(list(group_means[method].values()))),
                                   "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
                                   "tp": tp, "fp": fp, "fn": fn}
                saved_metrics = saved["methods"][method]
                if abs(metrics[method]["group_mean"] - saved_metrics["family_group_mean"]) > 1e-12:
                    errors.append(f"{panel_name}/{reference_key}/{method}: group mean differs")
                if abs(metrics[method]["micro_f1"] - saved_metrics["micro_f1"]) > 1e-12:
                    errors.append(f"{panel_name}/{reference_key}/{method}: micro F1 differs")
            summary[panel_name][reference_key] = {"passed": passed, "paired": paired_results, "methods": metrics}
    print(json.dumps({"verified": not errors, "summary": summary, "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
