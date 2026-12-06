#!/usr/bin/env python3
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


METHODS = ("full_readout_embedding", "full_readout_aligned", "full_readout_shuffled")
STRATA = ("stem_interior", "other", "canonical", "wobble")


def paired(candidate, control, seed=20261206, draws=10000):
    keys = sorted(candidate)
    diff = np.array([candidate[key] - control[key] for key in keys])
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n_groups": len(diff), "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def contrast(first, second, seed=20261206, draws=10000):
    common = sorted(set(first) & set(second))
    diff = np.array([first[group] - second[group] for group in common])
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n_groups": len(common), "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.reference.read_text().splitlines() if line]
    predictions = {}
    for method in METHODS:
        with gzip.open(args.predictions / f"{method}.json.gz", "rt") as stream:
            predictions[method] = json.load(stream)["pairs"]
    group_recall = {method: {stratum: defaultdict(list) for stratum in STRATA} for method in METHODS}
    for row in rows:
        truth = {tuple(pair) for pair in row["pairs"]}
        observed = set(row["observed"])
        interior = {(i, j) for i, j in truth if (i - 1, j + 1) in truth and (i + 1, j - 1) in truth}
        subsets = {"stem_interior": interior, "other": truth - interior,
                   "canonical": {(i, j) for i, j in truth if row["seq"][i] + row["seq"][j] in {"AU", "UA", "GC", "CG"}},
                   "wobble": {(i, j) for i, j in truth if row["seq"][i] + row["seq"][j] in {"GU", "UG"}}}
        for method in METHODS:
            predicted = {tuple(pair) for pair in predictions[method][row["name"]]}
            predicted = {(i, j) for i, j in predicted if i in observed and j in observed}
            for stratum, subset in subsets.items():
                if subset:
                    group_recall[method][stratum][row["group"]].append(len(predicted & subset) / len(subset))
    means = {method: {stratum: {group: float(np.mean(values)) for group, values in groups.items()}
                      for stratum, groups in strata.items()} for method, strata in group_recall.items()}
    effects = {}
    gains = {}
    for stratum in STRATA:
        common = set(means["full_readout_aligned"][stratum])
        for method in METHODS:
            common &= set(means[method][stratum])
        clean = {method: {group: means[method][stratum][group] for group in common} for method in METHODS}
        if not common:
            continue
        effects[stratum] = {"n_groups": len(common),
                            "means": {method: float(np.mean(list(values.values()))) for method, values in clean.items()},
                            "aligned_minus_embedding": paired(clean["full_readout_aligned"], clean["full_readout_embedding"]),
                            "aligned_minus_shuffled": paired(clean["full_readout_aligned"], clean["full_readout_shuffled"])}
        gains[stratum] = {group: clean["full_readout_aligned"][group] - clean["full_readout_shuffled"][group]
                          for group in common}
    p1 = contrast(gains["stem_interior"], gains["other"])
    p2 = contrast(gains["wobble"], gains["canonical"])
    output = {"analysis": "earlier_pdb_stratum_prediction_replication", "date": "2026-12-06",
              "reference": "projected_pairs", "bootstrap": {"draws": 10000, "seed": 20261206},
              "effects": effects,
              "predictions": {
                  "P1_stem_interior_gt_other": {**p1, "passed": p1["delta"] > 0 and p1["ci95"][0] > 0},
                  "P2_wobble_gt_canonical": {**p2, "passed": p2["delta"] > 0 and p2["ci95"][0] > 0},
              },
              "n_passed": int(p1["delta"] > 0 and p1["ci95"][0] > 0) + int(p2["delta"] > 0 and p2["ci95"][0] > 0)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
