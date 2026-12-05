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


def summarize_run(path):
    result = load(path)
    return {
        "path": str(path),
        "seed": result["seed"],
        "fixed_epochs": result.get("fixed_epochs", 0),
        "arms": {
            arm: {
                "selection": result["arms"][arm]["fit"].get("selection", "best_dev_early_stop"),
                "best_epoch": result["arms"][arm]["fit"]["best_epoch"],
                "dev_q3": result["arms"][arm]["dev_q3"],
                "test_q3": result["arms"][arm]["test_q3"],
                "test_pooled_q3": result["arms"][arm].get("test_pooled_q3"),
            }
            for arm in ARMS
        },
        "paired": result["paired"],
        "paired_pooled": result.get("paired_pooled"),
        "threshold_sensitivity": result.get("threshold_sensitivity"),
    }


def distribution(values):
    array = np.array(values, dtype=np.float64)
    return {"n": len(values), "mean": float(array.mean()), "std": float(array.std()),
            "min": float(array.min()), "max": float(array.max())}


def conservative_effect(runs, metric, contrast):
    effects = [run[metric][contrast] for run in runs]
    return {"n_proteins": effects[0]["n_proteins"],
            "delta": float(np.mean([effect["delta"] for effect in effects])),
            "ci95": [float(min(effect["ci95"][0] for effect in effects)),
                     float(max(effect["ci95"][1] for effect in effects))]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--fixed", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    original = summarize_run(args.original)
    fixed = [summarize_run(path) for path in args.fixed]
    across_seeds = {
        "test_q3": {arm: distribution([run["arms"][arm]["test_q3"] for run in fixed]) for arm in ARMS},
        "test_pooled_q3": {arm: distribution([run["arms"][arm]["test_pooled_q3"] for run in fixed])
                           for arm in ARMS},
        "paired": {contrast: distribution([run["paired"][contrast]["delta"] for run in fixed])
                   for contrast in CONTRASTS},
        "paired_pooled": {contrast: distribution([run["paired_pooled"][contrast]["delta"] for run in fixed])
                          for contrast in CONTRASTS},
        "harmful_at_0_005": {
            metric: {
                contrast: sum(run["threshold_sensitivity"][metric]["0.005"] == "harmful" for run in fixed)
                for contrast in CONTRASTS
            }
            for metric in ("per_protein", "pooled_residue")
        },
    }
    consolidated = {
        metric: {contrast: conservative_effect(fixed, metric, contrast) for contrast in CONTRASTS}
        for metric in ("paired", "paired_pooled")
    }
    consolidated["threshold_sensitivity"] = {
        metric: {str(threshold): classify_effects(effects, threshold)
                 for threshold in (0.004, 0.005, 0.006)}
        for metric, effects in (("per_protein", consolidated["paired"]),
                                ("pooled_residue", consolidated["paired_pooled"]))
    }
    consolidated["verdict"] = {
        metric: classify_effects(effects, 0.005)
        for metric, effects in (("per_protein", consolidated["paired"]),
                                ("pooled_residue", consolidated["paired_pooled"]))
    }
    output = {
        "analysis": "protein_fixed_epoch_multiseed_sensitivity",
        "date": "2026-12-05",
        "original_early_stop": original,
        "fixed_epoch_runs": fixed,
        "across_fixed_seeds": across_seeds,
        "consolidated": consolidated,
        "interpretation_rule": {
            "stable_harmful": "all fixed seeds and both aggregation metrics label the case harmful at delta=0.005",
            "sensitive": "the delta=0.005 verdict changes across seeds or aggregation metrics",
            "not_harmful": "no fixed seed labels the case harmful at delta=0.005",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    consolidated_path = args.out.with_name(args.out.stem + "_consolidated.json")
    consolidated_path.write_text(json.dumps(consolidated, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
