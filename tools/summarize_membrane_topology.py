#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np

from scientific_feature_audit import classify_effects


ARMS = ("no_moment", "aligned", "shuffled")
CONTRASTS = ("no_moment", "shuffled")


def load(path):
    return json.loads(path.read_text())


def distribution(values):
    array = np.array(values, dtype=np.float64)
    return {"n": len(values), "mean": float(array.mean()), "std": float(array.std()),
            "min": float(array.min()), "max": float(array.max())}


def conservative(runs, metric, contrast):
    effects = [run[metric][contrast] for run in runs]
    return {"n_proteins": effects[0]["n_proteins"],
            "delta": float(np.mean([effect["delta"] for effect in effects])),
            "ci95": [float(min(effect["ci95"][0] for effect in effects)),
                     float(max(effect["ci95"][1] for effect in effects))]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [load(path) for path in args.runs]
    across = {
        "balanced_accuracy": {arm: distribution([run["arms"][arm]["test"]["balanced_accuracy"] for run in runs])
                              for arm in ARMS},
        "macro_f1": {arm: distribution([run["arms"][arm]["test"]["macro_f1"] for run in runs]) for arm in ARMS},
        "paired": {contrast: distribution([run["paired"][contrast]["delta"] for run in runs])
                   for contrast in CONTRASTS},
        "paired_pooled": {contrast: distribution([run["paired_pooled"][contrast]["delta"] for run in runs])
                          for contrast in CONTRASTS},
    }
    consolidated = {
        metric: {contrast: conservative(runs, metric, contrast) for contrast in CONTRASTS}
        for metric in ("paired", "paired_pooled")
    }
    consolidated["threshold_sensitivity"] = {
        metric: {str(threshold): classify_effects(effects, threshold)
                 for threshold in (0.005, 0.01, 0.015)}
        for metric, effects in (("per_protein", consolidated["paired"]),
                                ("pooled_residue", consolidated["paired_pooled"]))
    }
    consolidated["verdict"] = {
        metric: classify_effects(effects, runs[0]["minimum_effect"])
        for metric, effects in (("per_protein", consolidated["paired"]),
                                ("pooled_residue", consolidated["paired_pooled"]))
    }
    output = {"analysis": "membrane_topology_multiseed_sensitivity", "date": "2026-12-06",
              "runs": [{"path": str(path), "seed": run["seed"], "verdict": run["verdict"],
                        "paired": run["paired"], "paired_pooled": run["paired_pooled"]}
                       for path, run in zip(args.runs, runs)],
              "across_seeds": across, "consolidated": consolidated}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    args.out.with_name(args.out.stem + "_consolidated.json").write_text(
        json.dumps(consolidated, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
