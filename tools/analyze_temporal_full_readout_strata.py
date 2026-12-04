#!/usr/bin/env python3
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


METHODS = ("full_readout_embedding", "full_readout_aligned", "full_readout_shuffled")
SPAN_BINS = ((4, 7), (8, 15), (16, 31), (32, 63), (64, 127), (128, 10**9))


def span_bin(i, j):
    span = j - i
    for index, (lo, hi) in enumerate(SPAN_BINS):
        if lo <= span <= hi:
            return index
    raise ValueError(span)


def paired(candidate, control):
    keys = sorted(candidate)
    diff = np.array([candidate[key] - control[key] for key in keys])
    rng = np.random.default_rng(20261206)
    draws = rng.choice(diff, (10000, len(diff)), replace=True).mean(axis=1)
    return {"n_groups": len(diff), "delta": float(diff.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads((args.panel / "panel_lock.json").read_text())
    prediction_dir = args.panel / "frozen_predictions"
    predictions = {}
    for method in METHODS:
        with gzip.open(prediction_dir / (method + ".json.gz"), "rt") as stream:
            predictions[method] = json.load(stream)["pairs"]
    report = {"panels": {}}
    for panel_name, spec in lock["panels"].items():
        with Path(spec["reference"]).open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        report["panels"][panel_name] = {}
        for reference_key in ("pairs", "raw_chemical_pairs"):
            totals = {method: defaultdict(lambda: np.zeros(3, dtype=np.int64)) for method in METHODS}
            group_recall = {method: {"stem_interior": defaultdict(list), "other": defaultdict(list),
                                     "canonical": defaultdict(list), "wobble": defaultdict(list)}
                            for method in METHODS}
            for row in rows:
                truth = {tuple(pair) for pair in row[reference_key]}
                observed = set(row["observed"])
                interior = {(i, j) for i, j in truth
                            if (i - 1, j + 1) in truth and (i + 1, j - 1) in truth}
                for method in METHODS:
                    predicted = {tuple(pair) for pair in predictions[method][row["name"]]}
                    predicted = {(i, j) for i, j in predicted if i in observed and j in observed}
                    for stratum, subset in (("all", truth), ("stem_interior", interior),
                                            ("other", truth - interior)):
                        tp = len(predicted & subset)
                        fp = len(predicted - truth) if stratum == "all" else 0
                        fn = len(subset - predicted)
                        totals[method][stratum] += (tp, fp, fn)
                    for stratum, subset in (("stem_interior", interior), ("other", truth - interior)):
                        if subset:
                            group_recall[method][stratum][row["group"]].append(
                                len(predicted & subset) / len(subset))
                    for stratum, chemistry in (("canonical", {"AU", "UA", "GC", "CG"}),
                                               ("wobble", {"GU", "UG"})):
                        subset = {(i, j) for i, j in truth if row["seq"][i] + row["seq"][j] in chemistry}
                        if subset:
                            group_recall[method][stratum][row["group"]].append(
                                len(predicted & subset) / len(subset))
                    for index, (lo, hi) in enumerate(SPAN_BINS):
                        subset = {(i, j) for i, j in truth if lo <= j - i <= hi}
                        if subset:
                            key = "span_" + str(index)
                            if key not in group_recall[method]:
                                group_recall[method][key] = defaultdict(list)
                            group_recall[method][key][row["group"]].append(
                                len(predicted & subset) / len(subset))
            methods_summary = {}
            for method in METHODS:
                strata = {}
                for stratum, (tp, fp, fn) in totals[method].items():
                    tp, fp, fn = map(int, (tp, fp, fn))
                    strata[stratum] = {"tp": tp, "fp": fp, "fn": fn,
                                       "f1": 2 * tp / max(1, 2 * tp + fp + fn),
                                       "recall": tp / max(1, tp + fn),
                                       "precision": tp / max(1, tp + fp)}
                methods_summary[method] = {"pooled": strata}
            effects = {}
            for stratum in ("stem_interior", "other", "canonical", "wobble",
                            "span_0", "span_1", "span_2", "span_3", "span_4", "span_5"):
                means = {}
                for method in METHODS:
                    groups = group_recall[method].get(stratum, {})
                    means[method] = {group: float(np.mean(values)) for group, values in groups.items()}
                common = set(means["full_readout_aligned"])
                for method in METHODS:
                    common &= set(means[method])
                if not common:
                    continue
                clean = {method: {group: means[method][group] for group in common} for method in METHODS}
                effects[stratum] = {
                    "n_groups": len(common),
                    "means": {method: float(np.mean(list(values.values()))) for method, values in clean.items()},
                    "aligned_minus_embedding": paired(clean["full_readout_aligned"], clean["full_readout_embedding"]),
                    "aligned_minus_shuffled": paired(clean["full_readout_aligned"], clean["full_readout_shuffled"]),
                }
            report["panels"][panel_name][reference_key] = {"methods": methods_summary, "effects": effects}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"out": str(args.out), "primary_effects": report["panels"]["primary"]["pairs"]["effects"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
